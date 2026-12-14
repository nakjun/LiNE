"""LiNE v0.19. Deterministic v0.14C refinement, mixed data and training-only table probes."""
import json
from shutil import copy2
import numpy as np
import torch
import line_v018 as parent
import line_v018b as sampling
from line_v017_common import ROOT, DATA, PRIOR, atomic
from line_mixed_data import digest
from check_line_v019_physics import BASE_SHA
from train_line_v014c import TrainingEpisode
from nedo_compact import FiveUpdateCloth

OUTPUT = ROOT/'outputs/line-v019'
SOURCE = PRIOR/'initial.pt'
LOCAL = parent.LOCAL
VERSION, SEED = 'v0.19',19019
STAGES = [
    dict(id=1,name='작업대 안정화·기본 접촉',updates=2000,horizon=8,prefix=0,mix=[.4,.35,.25]),
    dict(id=2,name='자기접촉·파지 전환',updates=3000,horizon=8,prefix=8,mix=[.15,.55,.30]),
    dict(id=3,name='손가락·자기접촉·장기 안정화',updates=5000,horizon=16,prefix=16,mix=[.1,.35,.55])]
LOSSES = parent.LOSSES | dict(table_weight=.5,finger_weight=.3,
    balanced_objective=parent.LOSSES['balanced_objective'] | dict(center_weight=.25,center_scale_mm=3.))
window_pool = sampling.window_pool


def rate(step):
    return 1e-7+1e-7*(1+np.cos(np.pi*(step-1)/9999)).item()


def initial_state():
    s=torch.load(SOURCE,weights_only=True,map_location='cpu')
    if (digest(SOURCE)!=BASE_SHA or s['physical_iterations']!=5 or not s['deterministic_energy']
        or s['dat'] or sum(t.numel() for t in s['network'].values())!=29142):
        raise ValueError('Wrong v0.14C source')
    return {k:s[k] for k in ('config','network','deterministic_energy','dat','physical_iterations','inertial_blend')} | dict(
        version=VERSION,source_sha256=BASE_SHA,seed=SEED,from_scratch=False,initialization='inertial',
        robot_contact_response='committed',curriculum=True,mixed_original_data=True,training_steps=0,stage=1)


def make_table(n,kind,variant):
    from run_nedo_robot_four_layer import sheet
    from scipy.spatial import ConvexHull
    rest,faces,_=sheet(n)
    rest *= (.234+.023*variant)/np.ptp(rest[:,0])
    rest[:,1]=.002
    initial=rest.copy()
    velocity=np.zeros_like(initial)
    if kind=='slide':
        angle=(variant+.3)*2*np.pi/3
        velocity[:,[0,2]]=(.045+.028*variant)*np.array([np.cos(angle),np.sin(angle)])
    if kind=='drop':
        initial[:,1]+=.0008+.0005*variant
    if kind=='fold':
        moving=initial[:,0]>0
        initial[moving,0]*=-1
        initial[moving,1]+=.0035+.0005*variant
    if kind=='release':
        initial[:,1]+=.008*np.maximum(initial[:,0]/rest[:,0].max(),0.)**2
    table=np.array([[i,j,k] for i in (-.4,.4) for j in (-.04,0.) for k in (-.4,.4)])
    hull=ConvexHull(table)
    triangles=hull.simplices.copy()
    a,b,c=table[triangles].transpose(1,0,2)
    flip=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1)<0
    triangles[flip]=triangles[flip,::-1]
    if not parent.pose_safe(np.vstack((initial,table)),np.vstack((faces,triangles+len(rest)))):
        raise ValueError('Unsafe table start')
    return dict(rest=rest.astype('f'),faces=faces.astype('i'),initial=initial.astype('f'),
                velocity=velocity.astype('f'),table=table.astype('f'),triangles=triangles.astype('i'))


def manifest(output=OUTPUT,version=VERSION):
    folder=output/'data'
    folder.mkdir(exist_ok=True,parents=True)
    data=json.loads((parent.OUTPUT/'data/manifest.json').read_bytes())
    copy2(parent.OUTPUT/'data/vto-source-tree.json',folder/'vto-source-tree.json')
    data['table_train']=[]
    for variant,n in enumerate((11,15,17)):
        for kind in ('rest','slide','drop','fold','release'):
            name=f'train-table-{kind}-{n}'
            path=folder/(name+'.npz')
            np.savez_compressed(path,**make_table(n,kind,variant))
            data['table_train'].append(dict(name=name,split='train',kind=kind,n=n,mu=.38+.06*variant,
                sha256=digest(path),dt=1/300,initial_ipc_clear=True))
    data['training_version']=version
    atomic(folder/'manifest.json',data)
    return data


def verify_assets(data,output=OUTPUT):
    parent.verify_assets(data)
    if {k:v for k,v in data.items() if k not in ('training_version','table_train')}!=json.loads(
            (parent.OUTPUT/'data/manifest.json').read_bytes()):
        raise ValueError('Mixed manifest drift')
    refs=json.loads((PRIOR/'references/manifest.json').read_bytes())['config']
    assert digest(DATA/'dataset.json')==refs['dataset_sha256']
    assert not set(refs['training']) & set(refs['selection']+refs['confirmation'])
    rows=[r for r in data['episodes'] if r['kind']=='robot_source']
    assert {r['name'] for r in rows}==set(refs['training']) and len(rows)==9
    assert len(data['episodes'])==27 and len(data['table_train'])==15
    for row in data['table_train']:
        assert row['split']=='train' and digest(output/'data'/(row['name']+'.npz'))==row['sha256']
    for row in rows:
        assert row['source']['split']=='train'
        for stage in STAGES:
            for mode in range(3):
                window_pool(row,stage,mode)


class ScratchCache(parent.ScratchCache):
    table_root=OUTPUT
    def get(self,row):
        episode,targets,valid=super().get(row)
        if row['kind']=='robot_source' and not hasattr(episode.sim,'finger_ids'):
            with np.load(DATA/row['source']['colliders']) as z:
                names=z['body_parts']
            assert len(names)==len(episode.sim.solver.body_query.backend.components)
            ids=[i for i,name in enumerate(names) if 'finger' in name]
            assert ids
            episode.sim.finger_ids=torch.tensor(ids,device='cuda',dtype=torch.long)
        return episode,targets,valid

    def tabletop(self,row,horizon):
        with np.load(self.table_root/'data'/(row['name']+'.npz')) as f:
            targets=np.repeat(f['initial'][None],horizon+1,0)
            sim=FiveUpdateCloth(f['rest'],f['faces'],targets,np.zeros(targets.shape[:2],bool),self.model,
                body_motion=(np.repeat(f['table'][None],horizon+1,0),f['triangles']),
                body_parts=['worktop/box'],body_surface_contacts=True,material_overrides={'friction':row['mu']})
            x,v=(torch.as_tensor(f[k],device='cuda') for k in ('initial','velocity'))
        sim.table_test=row
        return TrainingEpisode(sim,{}, {0:(x,v,self.model.initial_history(x[None]))},np.array([]),np.array([]),True)

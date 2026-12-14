"""LiNE v0.19B. Local refinement with motion, strain and external acceleration objectives."""
import math
import numpy as np
import torch
import torch.nn.functional as F
import line_v019 as parent
from line_mixed_data import digest
from line_v017_common import ROOT
from nedo_compact import FiveUpdateCloth
from train_line_v014c import TrainingEpisode

OUTPUT = ROOT/'outputs/line-v019b'
SOURCE_STEP = 250
SOURCE = parent.OUTPUT/'step-000250.pt'
SOURCE_SHA = 'be67dab93c134a39c1706d81c937dfc0525c65c67c6abe9de59c5823b0c02134'
VERSION,SEED = 'v0.19B',19020
LOCAL,STAGES,window_pool = parent.LOCAL,parent.STAGES,parent.window_pool
RADIUS = .0015
ACCELERATIONS = [(0.,0.,0.),(4.,0.,0.),(-4.,0.,0.),(0.,0.,4.),(0.,0.,-4.),
                 (0.,4.,0.),(0.,-4.,0.),(3.,-2.,-3.)]
LOSSES = parent.LOSSES | dict(table_weight=.15, response=dict(transport=.45,edge_tail=.08,
    force=.30,extension=1.15,compression=.75,min_delta_mm=.10),
    balanced_objective=parent.LOSSES['balanced_objective'] | dict(acceleration_weight=.001))


def rate(step):
    return 5e-9+2.25e-8*(1+math.cos(math.pi*(step-1)/9999))


def initial_state():
    if digest(SOURCE)!=SOURCE_SHA:
        raise ValueError('Parent checkpoint hash mismatch')
    s=torch.load(SOURCE,weights_only=True,map_location='cpu')
    assert s['version']==parent.VERSION and s['training_steps']==SOURCE_STEP
    assert s['physical_iterations']==5 and s['deterministic_energy'] and not s['dat']
    assert s['initialization']=='inertial' and s['robot_contact_response']=='committed'
    return s | dict(version=VERSION,seed=SEED,source_step=SOURCE_STEP,
                    source_sha256=SOURCE_SHA,training_steps=0,stage=1)


def manifest():
    return parent.manifest(OUTPUT,VERSION)


def verify_assets(data):
    assert data['training_version']==VERSION
    parent.verify_assets(data,OUTPUT)


class ScratchCache(parent.ScratchCache):
    table_root=OUTPUT

    def release(self,row,frame,horizon,acceleration=ACCELERATIONS[0]):
        episode,_,_=self.get(row)
        x,v,h,_=episode.state[frame]
        targets=np.repeat(x.cpu().numpy()[None],horizon+1,axis=0)
        sim=FiveUpdateCloth(episode.cloth['rest'],episode.cloth['faces'],targets,
            np.zeros(targets.shape[:2],bool),self.model,external_acceleration=acceleration)
        return TrainingEpisode(sim,{}, {0:(x,v,h)},np.array([]),np.array([]))


def response_terms(x,y,free,edges,lengths,rest,targets,valid,frame,cfg):
    # Include edges between a commanded point and a free neighbor. Penalize the
    # worst 1% plus the peak so one stretched segment cannot disappear in a mean.
    ratio=lengths/rest.clamp_min(1e-6)
    mobile=free[edges[:,0]] | free[edges[:,1]]
    violation=((ratio-cfg['extension']).relu()+(cfg['compression']-ratio).relu())*mobile
    tail=(violation/.1).topk(max(1,math.ceil(.01*len(edges)))).values
    penalty=F.smooth_l1_loss(tail,torch.zeros_like(tail),reduction='none')
    terms={'edge_tail':cfg['edge_tail']*(penalty.mean()+penalty[0])*.5}
    if targets is not None and valid is not None and bool(valid[frame-1:frame+1].all()):
        # Signed progress along each VBD displacement. Do not reward noise,
        # movement at rest, or motion opposite to the desired direction.
        target=(targets[frame]-targets[frame-1])*1000.
        mag=target.norm(dim=-1)
        active=free & (mag>=cfg['min_delta_mm'])
        projection=((y-x)*1000.*target).sum(-1)/mag.clamp_min(1e-6)
        deficit=(.85*mag-projection).relu()/mag.clamp_min(.25)
        cost=F.smooth_l1_loss(deficit,torch.zeros_like(deficit),reduction='none')
        terms['transport']=cfg['transport']*(cost*active).sum()/active.sum().clamp_min(1)
    return terms


@torch.no_grad()
def constrain_weights(model,origin):
    params=list(model.parameters())
    distance=torch.stack([(p-a).square().sum() for p,a in zip(params,origin,strict=True)]).sum().sqrt()
    if not torch.isfinite(distance):
        raise ValueError('Nonfinite optimizer update')
    if distance>RADIUS:
        factor=RADIUS/distance
        for p,a in zip(params,origin,strict=True):
            p.copy_(a+(p-a)*factor)
    return float(distance)


def audit_motion(folder):
    """Diagnostic only. No held-out trajectories enter the optimizer."""
    name='handoff-validation-00-01.npz'
    with np.load(parent.DATA/'episodes'/name) as s:
        masks=s['masks'].astype(bool)
        edges=s['edges']
        free=~masks.any(0)
        start=int(np.flatnonzero((masks[:-1]&~masks[1:]).any(1))[0])
    def measure(path):
        with np.load(path/name) as z:
            p=z['positions'].astype(float)
        travel=np.linalg.norm(np.diff(p[start:,free],axis=0),axis=-1).sum(0)
        lengths=np.linalg.norm(p[:,edges[:,0]]-p[:,edges[:,1]],axis=-1)
        return dict(travel_mm=float(np.median(travel)*1000),peak_edge_ratio=float((lengths/lengths[0]).max()))
    base=measure(parent.PRIOR/'validation/baseline')
    now=measure(folder)
    flags=[]
    if now['travel_mm']<base['travel_mm']*.5:
        flags.append('handoff/motion-loss')
    if now['peak_edge_ratio']>1.5:
        flags.append('handoff/overstretch')
    return dict(baseline=base,current=now,flags=flags,release_frame=start+1)

"""Frozen Panda commands for held-out sequential folding. Keep the old protocol intact."""
import json
from shutil import copy2

import numpy as np

from line_grasp import Pinch
from line_v017_common import DATA, ROOT, PRIOR, atomic
from line_validation_assets import file_digest

NAME = 'sequential-fold-validation-00-01'
PROTOCOL = 'table-fold-v2'
START = 9000


def read(path):
    return json.loads(path.read_bytes())


def save(path, **kw):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


def freeze_legacy_pinch(run):
    from replay_line_regrasp import Kinematics
    src = ROOT/'outputs/line-regrasp'
    info = read(src/'result.json')
    if info['case'] != NAME or info['step'] != START or info['sha256'] != file_digest(run/'step-009000.pt'):
        raise ValueError('Regrasp policy must originate from the audited 9,000-step replay')
    config = read(run/'references/manifest.json')['config']
    assert NAME in config['selection'] and NAME not in config['training']+config['confirmation']
    row = next(x for x in read(DATA/'dataset.json')['episodes'] if x['name']==NAME)
    path = DATA/row['colliders']
    assert row['split']=='validation' and file_digest(path)==row['colliders_sha256']
    with np.load(src/'trajectory.npz') as z, np.load(path) as archive, np.load(DATA/row['episode']) as original:
        body = dict(archive)
        q = z['qpos']
        cloth = dict(original)
        for key in ['time_s','rest','faces','grasp_ids']:
            np.testing.assert_array_equal(z[key],cloth[key])
        np.testing.assert_array_equal(body['time_s'],cloth['time_s'])
        from hashlib import sha256
        assert sha256(q.tobytes()+z['targets'].tobytes()+z['masks'].tobytes()).hexdigest()==info['control_sha256']
        k = Kinematics(path.parent,body,body['qpos'][0])
        pose = [k.pose(frame,points) for frame,points in zip(q,body['body_positions'],strict=True)]
        center,rotation = map(np.asarray,zip(*pose))
        np.testing.assert_allclose(center,z['tcp'],atol=1e-7)
        b = cloth['grasp_ids'][1]
        start, end = np.flatnonzero(z['active_grasp'][:,b])[[0,-1]]
    # No LiNE predictions or teacher positions are used as targets. Only robot poses are frozen.
    body['qpos'] = q
    cloth['masks'][:,b] = cloth['active_grasp'][:,b] = False
    cloth['targets'][:,b] = center
    folder = run/'panda-pinch-v1'
    folder.mkdir(exist_ok=True)
    save(folder/'geometry.npz',**body)
    save(folder/'controls.npz',**cloth,center=center,rotation=rotation,fingers=q[:,k.arm['finger']],
         start=start,end=end)
    atomic(folder/'commands.json',dict(protocol=folder.name,case=NAME,source=info['sha256'],
           geometry=file_digest(folder/'geometry.npz'),controls=file_digest(folder/'controls.npz')))


def inputs_for(run):
    folder = run/PROTOCOL
    sign = read(folder/'commands.json')
    if sign['protocol']!=PROTOCOL or sign['case']!=NAME or not sign['grasp']['acquired']:
        raise ValueError('Invalid fold protocol')
    command_run=ROOT/'outputs/line-v018b' if run.name in ('line-v019','line-v019b') else run
    if sign['source']!=file_digest(command_run/f'step-{START:06d}.pt'):
        raise ValueError('Unexpected reference checkpoint for the B approach')
    for name in ('geometry','controls'):
        if sign[name]!=file_digest(folder/(name+'.npz')):
            raise ValueError(f'Changed {name} for frozen handoff')
    with np.load(folder/'controls.npz') as z, np.load(folder/'geometry.npz') as body:
        inputs, robot = dict(z),dict(body)
    np.testing.assert_array_equal(inputs['time_s'],robot['time_s'])
    a,b = inputs['grasp_ids']
    release,clear,start = map(int,(inputs['a_release'],inputs['a_clear'],inputs['start']))
    assert 0<release<clear<start<=int(inputs['end'])<len(inputs['time_s'])-1
    assert (release,clear,start,int(inputs['end'])+1,b)==(
        sign['first_release'],sign['first_clear'],sign['b_close'],sign['b_release'],sign['selected_vertex'])
    assert np.all(inputs['masks'][:release,a]) and inputs['masks'].sum()==release
    np.testing.assert_allclose(np.diff(inputs['center'][:clear+1],axis=0),0.,atol=1e-6)
    np.testing.assert_allclose(np.diff(inputs['a_tcp'][clear:],axis=0),0.,atol=1e-5)
    assert list(robot['body_parts']).count('worktop/box')==1
    assert np.array_equal(inputs['masks'],inputs['active_grasp'])
    assert not inputs['masks'][int(inputs['a_release']):].any()
    inputs.update(body_positions=robot['body_positions'],body_faces=robot['body_faces'],body_surface_contacts=True)
    return inputs, robot


def acquire(inputs, poses):
    """Use the three committed poses immediately preceding the closing command."""
    b = inputs['grasp_ids'][1]
    start,end = int(inputs['start']),int(inputs['end'])
    c,r = inputs['center'],inputs['rotation']
    grip = Pinch(max_radius=.008,closed_gap=.0135)
    for k in range(start-grip.dwell+1,start+1):
        delta = poses[k-1,b].astype(float)-c[k]
        speed = np.linalg.norm(delta-(poses[k-2,b].astype(float)-c[k-1]))/np.diff(inputs['time_s'][k-1:k+1])[0]
        ok = grip.observe(poses[k-1,b],c[k],r[k],inputs['fingers'][k],speed)
    if ok:
        t = slice(start,end+1)
        inputs['masks'][t,b] = inputs['active_grasp'][t,b] = True
        inputs['targets'][t,b] = c[t]+r[t]@grip.offset
    return dict(acquired=bool(ok),frame=start,distance_mm=float(np.linalg.norm(delta)*1000),
                speed_m_s=float(speed))


def vbd(run):
    from cloth_benchmark.newton_backend import replay
    from robot_cloth_contact import audit_robot_contact
    from run_nedo_robot_four_layer import audit_reference
    from check_nedo_fold import ipc
    ipc.set_logger_level(ipc.LoggerLevel.error)
    folder = run/PROTOCOL
    poses, grasp = [], []
    for it,sub in [(64,4),(32,2)]:
        data,robot = inputs_for(run)
        start = int(data['start'])
        grab = {}
        def close_jaw(prefix):
            grab.update(acquire(data,prefix))
            print(it,grab,flush=True)
        _,cur = replay(data,'vbd',it,sub,len(data['time_s'])-1,capture=True,
                       update_pins=(start,close_jaw))
        assert grab
        poses.append(cur)
        grasp.append(grab)
        if it==64:
            masks = data['masks'].copy()
    p,coarse = poses
    error = np.sqrt(np.square(p.astype(float)-coarse).sum(-1).mean(-1))*1000
    valid = np.isfinite(error) & (error<=1.)
    cloth = audit_reference(p,data['rest'],data['faces'],data['edges'])
    body = audit_robot_contact(p,data['faces'],data['edges'],robot,masks)
    table = audit_robot_contact(p,data['faces'],data['edges'],robot,masks,worktop=True)
    for i in (cloth['pose_intersections_frames']+cloth['unsafe_committed_frame_segments']+
              body['penetrating_frames']+body['unsafe_frame_paths']+table['penetrating_frames']+table['unsafe_frame_paths']):
        valid[max(i-1,0):i+2] = False
    if grasp[0]['acquired'] != grasp[1]['acquired']:
        valid[start:] = False
    save(folder/'vbd.npz',positions=p,valid=valid,coarse=coarse,masks=masks)
    atomic(folder/'reference.json',dict(grasps=grasp,valid=int(valid.sum()),total=len(p),
           table_paths=len(table['unsafe_frame_paths']),robot_paths=len(body['unsafe_frame_paths']),
           self_paths=len(cloth['unsafe_committed_frame_segments']),
           commands=read(folder/'commands.json'),sha256=file_digest(folder/'vbd.npz')))
    print('Audited VBD frames',valid.sum(),flush=True)


def neural_replay(data,robot,model):
    from nedo_compact import FiveUpdateCloth
    from train_nedo_startup import capture_rollout
    def simulate(length):
        sim = FiveUpdateCloth(data['rest'],data['faces'],data['targets'][:length],data['masks'][:length],
                              model,body_motion=(robot['body_positions'][:length],robot['body_faces']),
                              body_parts=robot['body_parts'],body_surface_contacts=True)
        return capture_rollout(sim,model,5,capture_update=True)
    start = int(data['start'])
    prefix = simulate(start)
    grasp = acquire(data,prefix)
    poses = simulate(len(data['time_s']))
    np.testing.assert_array_equal(prefix, poses[:start])
    if grasp['acquired']:
        b = data['grasp_ids'][1]
        np.testing.assert_array_equal(poses[start-1,b],poses[start,b])
    return poses,grasp


def replay_weights(run,checkpoint,destination):
    from nedo_compact import load_optimizer
    from check_line_reproducibility import compare
    from evaluate_line_v015b import inspect_trajectory
    from check_nedo_fold import ipc
    ipc.set_logger_level(ipc.LoggerLevel.error)
    data,robot = inputs_for(run)
    model = load_optimizer(checkpoint)
    for index in range(2):
        trial = data | {key:data[key].copy() for key in ('active_grasp','masks','targets')}
        cur,grab = neural_replay(trial,robot,model)
        if index==0:
            p,grasp,inputs = cur,grab,trial
        if grab!=grasp or not np.array_equal(p,cur):
            raise ValueError('Non-deterministic pinch replay')
    observations = [compare(p,cur)]
    stats = inspect_trajectory(p,inputs,robot)
    from robot_cloth_contact import audit_robot_contact
    table = audit_robot_contact(p,inputs['faces'],inputs['edges'],robot,inputs['masks'],worktop=True)
    k,b = grasp['frame'],int(inputs['grasp_ids'][1])
    stats.update(table_paths=len(table['unsafe_frame_paths']),table_depth_mm=table['max_vertex_penetration_mm'],
                 b_step_mm=float(1000*np.linalg.norm(p[k,b]-p[k-1,b])),
                 dual_grasp_frames=int((inputs['active_grasp'].sum(1)>1).sum()))
    assert stats['dual_grasp_frames']==0
    dt = float(np.diff(inputs['time_s']).mean())
    stats.update(grasp=grasp,protocol=PROTOCOL,repeatability=observations,
                 command_sha256=read(run/PROTOCOL/'commands.json')['controls'],
                 jitter_acceleration_rms_m_s2=float(np.sqrt(np.square(np.diff(p.astype(float),n=2,axis=0)).sum(-1).mean())/dt**2))
    save(destination,positions=p,masks=inputs['masks'])
    atomic(destination.with_suffix('.json'),dict(sha256=file_digest(checkpoint),stats=stats,
            trajectory_sha256=file_digest(destination),commands=read(run/PROTOCOL/'commands.json')))
    print('Replayed',checkpoint.name,grasp,stats['self_paths'],stats['robot_paths'],flush=True)


def fold_metrics(run,checkpoint):
    """Compare both networks over identical VBD frames and disclose any missed grasp."""
    folder = run/PROTOCOL
    step = int(checkpoint.stem.split('-')[-1])
    path = folder/f'{step:06d}.npz'
    if not path.with_suffix('.json').exists():
        replay_weights(run,checkpoint,path)
    commands = read(folder/'commands.json')
    meta = read(folder/'reference.json')
    if meta['commands']!=commands or file_digest(folder/'vbd.npz')!=meta['sha256']:
        raise ValueError('Stale VBD reference')
    with np.load(folder/'vbd.npz') as z:
        reference,valid,masks = z['positions'],z['valid'],z['masks']
    trials = []
    for file,weight in [(folder/'baseline.npz',PRIOR/'initial.pt'),(path,checkpoint)]:
        saved = read(file.with_suffix('.json'))
        if (saved['commands']!=commands or saved['sha256']!=file_digest(weight)
                or saved['trajectory_sha256']!=file_digest(file)):
            raise ValueError('Incompatible fold replay')
        with np.load(file) as z:
            trials.append((saved['stats'],z['positions']))
            masks |= z['masks']
    # Do not report a pose error against a different command outcome.
    if not all(g['acquired'] for g in meta['grasps']) or not all(stat['grasp']['acquired'] for stat,_ in trials):
        valid[meta['grasps'][0]['frame']:] = False
    for item,p in trials:
        free = ~masks & valid[:,None]
        sq = np.square(p.astype(float)-reference).sum(-1)
        item.update(audited_rmse_mm=float(1000*np.sqrt(sq[free].mean())) if free.any() else None,
                    audited_frames=int(valid.sum()),reference_frames=len(valid),
                    final_reference_valid=bool(valid[-1]),full_reference_valid=bool(valid.all()),
                    rollout_mm=float(1000*np.sqrt(sq[1:][~masks[1:]].mean())) if valid.all() else None,
                    final_mm=float(1000*np.sqrt(sq[-1,~masks[-1]].mean())) if valid[-1] else None,
                    reference_grasp=meta['grasps'][0],
                    metric_note='Panda poses planned on 9k, shared across solvers. A failed pinch remains free. RMSE excludes pins and divergent grasp outcomes.')
    return trials[1][0],trials[0][0]


def publish_fold(run,step,checkpoint,cases):
    metric,base = fold_metrics(run,checkpoint)
    tag=run.name.removeprefix('line-') if run.name in ('line-v019','line-v019b') else 'v018b'
    folder = run/'validation'/f'{tag}-{step:06d}'
    sig = read(folder/'summary.json')['config']
    if sig['sha256']!=file_digest(checkpoint):
        raise ValueError('Unmatched checkpoint')
    cases = cases | {NAME:metric}
    sig.update(cases=list(cases),fold_protocol=PROTOCOL)
    target = folder/f'{NAME}.npz'
    tmp = target.with_suffix('.tmp')
    copy2(run/PROTOCOL/f'{step:06d}.npz',tmp)
    tmp.replace(target)
    atomic(folder/'summary.json',dict(config=sig,cases=cases))
    before = read(PRIOR/'validation/baseline/summary.json')['cases'] | {NAME:base}
    atomic(run/'rmse-validation/summary.json',dict(trial=folder.name,cases={
        name:dict(methods=dict(before=before[name],line=value)) for name,value in cases.items()}))
    return cases,base


if __name__=='__main__':
    run = ROOT/'outputs/line-v018b'
    vbd(run)

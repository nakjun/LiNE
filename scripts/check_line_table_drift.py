"""Measure ungrasped tabletop drift in saved runs and matched, zero-history probes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
from line_fold_validation import ROOT, PRIOR, PROTOCOL, inputs_for, file_digest, read, atomic

RUN = ROOT/'outputs/line-v018b'
FOLDER = RUN/PROTOCOL
FIRST, LAST = 396, 500
T = LAST-FIRST+1


def measure(p, weights, dt):
    center = (weights@p)[:,[0,2]]*1000.
    speed = np.linalg.norm(np.diff(center,axis=0),axis=1)/dt
    return dict(net_mm=float(np.linalg.norm(center[-1]-center[0])),
                path_mm=float(speed.sum()*dt),p95_mm_s=float(np.percentile(speed,95)),
                final_10_step_mean_mm_s=float(speed[-10:].mean()))


def robot_gap_mm(p,body,robot):
    lower,upper = p.min(1),p.max(1)
    distances = []
    parts = np.split(robot['body_faces'],robot['body_face_offsets'][1:-1])
    for name,faces in zip(robot['body_parts'],parts,strict=True):
        if name.startswith('worktop/'):
            continue
        box = body[:,np.unique(faces)]
        d = np.maximum(np.maximum(box.min(1)-upper,lower-box.max(1)),0.)
        distances.append(np.linalg.norm(d,axis=1).min())
    return float(1000*min(distances))


def probe(x, robot, model, initial, vx):
    import torch
    from nedo_compact import FiveUpdateCloth
    from train_nedo_startup import capture_rollout
    still = np.repeat(robot['body_positions'][FIRST:FIRST+1],T,axis=0)
    sim = FiveUpdateCloth(x['rest'],x['faces'],x['targets'][:T],np.zeros_like(x['masks'][:T]),model,
                          body_motion=(still,robot['body_faces']),body_parts=robot['body_parts'],
                          body_surface_contacts=True)
    original = sim.solver.prepare
    def initialize(state, control):
        sim.solver.prepare = original
        state.positions.copy_(torch.as_tensor(initial,device=state.positions.device))
        state.velocity[:,0] = vx
        return original(state,control)
    sim.solver.prepare = initialize
    poses = capture_rollout(sim,model,5,capture_update=True)
    poses[0] = initial
    assert np.isfinite(poses).all() and robot_gap_mm(poses,still,robot)>25
    return poses


def main():
    import torch
    from nedo_compact import load_optimizer
    torch.set_num_threads(1)
    x,r = inputs_for(RUN)
    assert int(x['a_clear'])==FIRST and LAST<int(x['start'])
    dt = float(x['time_s'][1]-x['time_s'][0])
    a,b,c = x['rest'][x['faces']].transpose(1,0,2)
    w = np.bincount(x['faces'].ravel(),np.repeat(np.linalg.norm(np.cross(b-a,c-a),axis=1),3))
    w /= w.sum()
    results = dict(frames=[FIRST,LAST],seconds=dt*(T-1),commands=read(FOLDER/'commands.json'),
                   replay={},probes={},checkpoints={})
    sl = slice(FIRST,LAST+1)
    for tag in ('baseline','009000','vbd'):
        with np.load(FOLDER/(tag+'.npz')) as z:
            assert not z['masks'][sl].any()
            p = z['positions'][sl]
        gap = robot_gap_mm(p,r['body_positions'][sl],r)
        assert gap>25
        results['replay'][tag] = measure(p,w,dt)|dict(arm_clearance_lower_mm=gap)
    # The VBD shape here is merely a common initial geometry, not a position target.
    flat = x['rest'].copy()
    flat[:,1] = float(x['table_y'])+.002
    tests = [('flat_rest',flat,0.),('flat_slide',flat,.12),('fold_rest',p[0].copy(),0.)]
    for label,weight in [('baseline',PRIOR/'initial.pt'),('009000',RUN/'step-009000.pt')]:
        results['checkpoints'][label] = file_digest(weight)
        assert read(FOLDER/(label+'.json'))['sha256']==results['checkpoints'][label]
        model = load_optimizer(weight)
        for key,initial,vx in tests:
            trajectory = probe(x,r,model,initial,vx)
            summary = measure(trajectory,w,dt)
            results['probes'].setdefault(key,{})[label] = summary
            print(key,label,summary,flush=True)
    atomic(FOLDER/'drift.json',results)


if __name__=='__main__':
    main()

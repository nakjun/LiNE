"""Independent tabletop regression probes for LiNE. Evaluation only, no training data."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np

from line_v017_common import ROOT, PRIOR, atomic
from line_validation_assets import file_digest
from check_line_table_drift import measure
from run_nedo_robot_four_layer import sheet, audit_reference
from robot_cloth_contact import audit_robot_contact

BASE = PRIOR / "initial.pt"
BASE_SHA = "56da2b4f068a9059cf875c26ed00c7df5b0d9c2d00e4d346f6d8c9d56a1a30e2"
OUTPUT = ROOT / "outputs/line-v019/physics"
STEPS = 150
DT = 1 / 300
CASES = {"rest": (0., 0.), "slide_x": (.12, 0.), "slide_neg_z": (0., -.12), "drop": (0., 0.)}


def scene():
    from scipy.spatial import ConvexHull
    rest, faces, edges = sheet(13)
    rest *= .30 / np.ptp(rest[:, 0])
    rest[:, 1] = .002
    box = np.array([[x,y,z] for x in (-.5,.5) for y in (-.05,0.) for z in (-.5,.5)])
    hull = ConvexHull(box)
    triangles = hull.simplices.copy()
    a,b,c = box[triangles].transpose(1,0,2)
    flip = (np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1)<0
    triangles[flip] = triangles[flip,::-1]
    body = dict(body_positions=np.repeat(box.astype('f')[None],STEPS+1,0),
                body_faces=triangles.astype('i'),body_face_offsets=np.array([0,len(triangles)]),
                body_parts=np.array(['worktop/box']))
    a,b,c = rest[faces].transpose(1,0,2)
    masses = np.bincount(faces.ravel(),np.repeat(np.linalg.norm(np.cross(b-a,c-a),axis=1),3))
    return rest.astype('f'), faces.astype('i'), edges.astype('i'), masses/masses.sum(), body


def simulate(net, rest, faces, body, masks, key):
    from nedo_compact import FiveUpdateCloth
    from train_nedo_startup import capture_rollout
    x = rest.copy()
    if key == 'drop':
        x[:,1] += .05
    sim = FiveUpdateCloth(x,faces,np.broadcast_to(x,(STEPS+1,*x.shape)).copy(),masks,net,
                          body_motion=(body['body_positions'],body['body_faces']),
                          body_parts=body['body_parts'],body_surface_contacts=True)
    if abs(sim.solver.model.config.dt-DT)>1e-9:
        raise ValueError("Unexpected solver time step")
    original = sim.solver.prepare
    def start(state,control):
        sim.solver.prepare = original
        state.velocity[:,0],state.velocity[:,2] = CASES[key]
        return original(state,control)
    sim.solver.prepare = start
    return capture_rollout(sim,net,5,capture_update=True)


def evaluate(checkpoint):
    from nedo_compact import load_optimizer
    net = load_optimizer(checkpoint)
    if net.physical_iterations!=5 or not net.deterministic_energy:
        raise ValueError("Only deterministic five-update checkpoints can be compared")
    rest,faces,edges,w,body = scene()
    masks = np.zeros((STEPS+1,len(rest)),bool)
    cases = {}
    for key,(vx,vz) in CASES.items():
        p = simulate(net,rest,faces,body,masks,key)
        if p.shape != (STEPS+1,*rest.shape) or not np.isfinite(p).all():
            raise ValueError(f"Invalid rollout for {key}")
        item = measure(p,w,DT)
        cloth = audit_reference(p,rest,faces,edges)
        table = audit_robot_contact(p,faces,edges,body,masks,worktop=True)
        center = w@p
        item.update(self_paths=len(cloth['unsafe_committed_frame_segments']),
                    table_paths=len(table['unsafe_frame_paths']),table_depth_mm=table['max_vertex_penetration_mm'],
                    support_exit=bool(np.abs(p[:,:,[0,2]]).max()>.5),
                    final_height_mm=float(center[-1,1]*1000),
                    fall_mm_at_60ms=float((center[0,1]-center[18,1])*1000),
                    forward_mm=float((center[-1]-center[0]) @ np.array([vx,0,vz])/.12*1000))
        cases[key] = item
        print(checkpoint.name,key,item,flush=True)
    return dict(sha256=file_digest(checkpoint),initialization=net.initialization,updates=5,
                parameters=sum(t.numel() for t in net.parameters()),dt=DT,steps=STEPS,cases=cases)


def screen(cases):
    reasons = []
    for key in CASES:
        v = cases[key]
        if v['support_exit'] or v['self_paths'] or v['table_paths']:
            reasons.append(key+'/collision-or-exit')
        if v['final_10_step_mean_mm_s']>5:
            reasons.append(key+'/residual-speed')
        if not .5 <= v['final_height_mm'] <= 3.5:
            reasons.append(key+'/settling')
        if key in ('rest','drop') and v['path_mm']>1:
            reasons.append(key+'/lateral-drift')
        if key.startswith('slide') and not (.1 <= v['forward_mm'] <= v['path_mm']+1e-6 and v['path_mm']<=5):
            reasons.append(key+'/slide')
        if key=='drop' and not 12 <= v['fall_mm_at_60ms'] <= 23:
            reasons.append(key+'/gravity')
    return reasons


if __name__ == '__main__':
    import torch
    from check_nedo_fold import ipc
    torch.set_num_threads(1)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',nargs='*',type=Path,default=[BASE])
    args = parser.parse_args()
    if file_digest(BASE)!=BASE_SHA:
        raise ValueError("v0.14C reference changed")
    for path in args.checkpoints:
        result = evaluate(path)
        result['protocol']='table-v019-01'
        result['diagnostic_flags']=screen(result['cases'])
        atomic(OUTPUT/(result['sha256']+'.json'),result)

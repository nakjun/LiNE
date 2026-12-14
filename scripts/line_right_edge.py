"""Closed-loop rightmost-vertex demo alongside the frozen tabletop comparison."""
import argparse
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
from line_fold_validation import ROOT, PROTOCOL, inputs_for, file_digest, read, save, atomic
from line_table_fold import Rig, TOP, CLEAR, RELEASE, LAST, FIRST_OPEN, blend, arc
from line_grasp import Pinch
from run_nedo_robot_demo import to_world

RUN=ROOT/'outputs/line-v019'
VIEW=(-1.,.04,2.2)
TRAVEL,ABOVE,DOWN,TOUCH,CLOSE=407,510,525,618,639


def rightmost(p,faces):
    # The parallel camera's horizontal axis is up x eye. Search the deformed
    # silhouette, including folds that are not boundaries in the rest mesh.
    right=np.cross([0.,0.,1.],VIEW)
    u=to_world(p)@(right/np.linalg.norm(right))
    xz=p[:,[0,2]].astype(float)
    a,b,c=xz[faces].transpose(1,0,2)
    def cross(v,w):
        return v[:,0]*w[:,1]-v[:,1]*w[:,0]
    det=cross(b-a,c-a)
    good=np.abs(det)>1e-10
    for j in np.argsort(-u,kind='stable'):
        if p[j,1]<=TOP:
            continue
        s=np.divide(cross(xz[j]-a,c-a),det,out=np.zeros_like(det),where=good)
        t=np.divide(cross(b-a,xz[j]-a),det,out=np.zeros_like(det),where=good)
        weights=np.stack([1-s-t,s,t],1)
        heights=(p[faces,1]*weights).sum(1)
        if not np.any(good & (weights.min(1)>=-1e-6) & (heights>p[j,1]+.0005)):
            return int(j),float((u.max()-u[j])*1000)
    raise ValueError('No exposed right-side vertex')


def run(step,method='current'):
    import torch
    from nedo_compact import FiveUpdateCloth,load_optimizer
    from nedo.state import Control
    from train_nedo_startup import capture_rollout
    from evaluate_line_v015b import inspect_trajectory
    from robot_cloth_contact import audit_robot_contact
    from check_nedo_fold import ipc
    ipc.set_logger_level(ipc.LoggerLevel.error)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    from line_v017_common import PRIOR
    tag=f'{step:06d}' if method=='current' else method
    ckpt=PRIOR/'initial.pt' if method=='baseline' else RUN/f'step-{tag}.pt'
    data,robot=inputs_for(RUN)
    cmd=read(RUN/PROTOCOL/'commands.json')
    rig=Rig()
    frames=np.arange(len(robot['qpos']))
    opening=.024-.015*blend(frames,TRAVEL,ABOVE)
    opening-=.003*blend(frames,585,TOUCH)+.001*blend(frames,TOUCH,CLOSE-2)
    data['fingers'][:RELEASE]=opening[:RELEASE,None]
    q,body=robot['qpos'],robot['body_positions']
    for v in (q,body,data['center'],data['rotation']):
        v[CLEAR+1:]=v[CLEAR]
    pinch=Pinch(max_radius=.008,closed_gap=.0135)
    prev=None
    above=None
    selected=None
    grasp=None
    path=None
    center,rot=data['center'],data['rotation']
    result={}
    def plan(k,p):
        nonlocal selected,above,prev,grasp,path
        if selected is None:
            selected,offset=rightmost(p,data['faces'])
            result.update(vertex=selected,screen_deficit_mm=offset,search_xyz=p[selected].tolist())
            # Observe once. The geometric target stays fixed through travel,
            # descent and closure. Only the grasp test observes it again.
            above=p[selected].astype(float)
            above[1]=center[CLEAR,1]
            print('Selected',result,flush=True)
        point=p[selected].astype(float)
        if path is None:
            goal=center[CLEAR]+(above-center[CLEAR])*blend(k,TRAVEL,ABOVE)
            goal[1]+=(TOP+.00955-above[1])*blend(k,DOWN,TOUCH)
            goal[1]-=.00045*blend(k,585,TOUCH)
        else:
            goal=path[k]
        q[k]=q[k-1]
        center[k],rot[k]=rig.move(goal,q[k],q[k-1],data['fingers'][k,0],body[k])
        # Turn the pads across the corner rather than landing along one edge.
        if TRAVEL<k<=ABOVE:
            wrist=rig.arm['q'][-1]
            q[k,wrist]-=np.pi/4*(blend(k,TRAVEL,ABOVE)-blend(k-1,TRAVEL,ABOVE))
            assert rig.arm['range'][-1,0]<q[k,wrist]<rig.arm['range'][-1,1]
            center[k],rot[k]=rig.pose(q[k],body[k])
        if path is None:
            diff=point-center[k]
            speed=np.linalg.norm(diff-prev)*300 if prev is not None else np.inf
            prev=diff
            if k>=CLOSE-2:
                ok=pinch.observe(point,center[k],rot[k],data['fingers'][k],speed)
                if k<=CLOSE+4 or k%10==0:
                    print(k, np.round(1000*diff,2),round(speed,3),pinch.ready,flush=True)
                if ok or k==CLOSE+54:
                    grasp=k if ok else None
                    result.update(acquired=bool(ok),frame=k,distance_mm=float(1000*np.linalg.norm(diff)),
                                  speed_m_s=float(speed))
                    print('Grip',result,flush=True)
                    i=np.arange(LAST+1)
                    end=center[k].copy()
                    if ok:
                        end[2]=-.09
                        end[1]=TOP+.031
                    path=arc(center[k],end,blend(i,k+14,RELEASE-17),.126 if ok else 0.)
                    path+=blend(i,RELEASE+20,LAST)[:,None]*[.03,.145,.198]
        if grasp is not None and k<RELEASE:
            data['masks'][k,selected]=True
            data['targets'][k,selected]=pinch.target(center[k],rot[k])
        elif k==RELEASE:
            pinch.release()
    if method=='vbd':
        from cloth_benchmark.newton_backend import replay
        _,poses=replay(data,'vbd',64,4,LAST,capture=True,feedback=(CLEAR+1,plan))
    else:
        model=load_optimizer(ckpt)
        sim=FiveUpdateCloth(data['rest'],data['faces'],data['targets'],data['masks'],model,
                body_motion=(body,robot['body_faces']),body_parts=robot['body_parts'],body_surface_contacts=True)
        original=sim.solver.finish
        def after(state):
            original(state)
            k=sim.solver.frame_index+1
            if CLEAR<k<=LAST:
                plan(k,state.positions.detach().cpu().numpy())
                fixed,ids,control=sim.controls[k-1]
                control.body_next.copy_(torch.as_tensor(body[k]))
                if data['masks'][k].any():
                    fixed=torch.as_tensor(data['masks'][k],device='cuda')
                    ids=fixed.nonzero().flatten()
                    target=torch.as_tensor(data['targets'][k,selected],device='cuda',dtype=torch.float32)
                    sim.controls[k-1]=(fixed,ids,Control(control.body_current,control.body_next,target[None]))
        sim.solver.finish=after
        poses=capture_rollout(sim,model,5,capture_update=True)
    masks=data['masks']
    assert not (masks.sum(1)>1).any() and not masks[FIRST_OPEN:CLEAR+1].any()
    if grasp is not None:
        np.testing.assert_allclose(poses[grasp,selected],poses[grasp-1,selected],rtol=0,atol=1e-7)
        result['jump_mm']=float(np.linalg.norm(poses[grasp,selected]-poses[grasp-1,selected])*1000)
        data['targets'][grasp:RELEASE,selected]=center[grasp:RELEASE]+rot[grasp:RELEASE]@(
            rot[grasp].T@(poses[grasp,selected]-center[grasp]))
    data['active_grasp']=masks.copy()
    data['grasp_ids'][1]=selected
    data['start']=np.array(result['frame'])
    data['targets'][~masks]=0.
    old=RUN/PROTOCOL/f'{tag}.npz'
    if old.exists() and method!='vbd':
        with np.load(old) as z:
            np.testing.assert_array_equal(poses[:CLEAR+1],z['positions'][:CLEAR+1])
    low=body[:,:-8]
    gap=np.where((abs(low[:,:,0])<.315)&(abs(low[:,:,2])<.32),low[:,:,1]-TOP,np.inf).min()
    if gap<0:
        raise ValueError('Robot collides with table')
    stats=inspect_trajectory(poses,data,robot)
    table=audit_robot_contact(poses,data['faces'],data['edges'],robot,masks,worktop=True)
    result.update(travel=TRAVEL,above=ABOVE,down=DOWN,touch=TOUCH,
                  height_variation_mm=float(np.ptp(center[TRAVEL:ABOVE+1,1])*1000),
                  descent_lateral_mm=float(np.linalg.norm(center[DOWN:result['frame']+1,::2]-center[DOWN,::2],axis=1).max()*1000),
                  dual_grasp_frames=int((masks.sum(1)>1).sum()),table_paths=len(table['unsafe_frame_paths']),
                  tool_height_mm=float(gap*1000),**stats)
    folder=RUN/'right-edge'/tag
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'motion.npz'
    save(path,positions=poses,masks=masks,qpos=q,time_s=data['time_s'],faces=data['faces'],
         grasp_ids=data['grasp_ids'],center=center,rotation=rot)
    atomic(folder/'report.json',dict(step=step,method=method,checkpoint=None if method=='vbd' else file_digest(ckpt),
          solver='VBD 64x4' if method=='vbd' else 'LiNE 5',trajectory_sha256=file_digest(path),
          view=VIEW,fixture=cmd['fixture'],first_release=FIRST_OPEN,first_clear=CLEAR,b_close=result['frame'],
          b_release=RELEASE,result=result))
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--step',type=int)
    parser.add_argument('--v019b',action='store_true')
    parser.add_argument('--method',choices=['current','baseline','vbd'],default='current')
    args=parser.parse_args()
    if args.v019b:
        RUN=ROOT/'outputs/line-v019b'
    if (args.method=='current') != (args.step is not None):
        parser.error('--step is for current checkpoints only')
    run(args.step,args.method)

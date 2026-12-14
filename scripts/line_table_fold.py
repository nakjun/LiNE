"""Generate the sequential tabletop protocol. No teacher states, guides or floor clamping."""
import os
from pathlib import Path
import argparse
import numpy as np

from line_v017_common import DATA, ROOT, atomic
from line_fold_validation import NAME, PROTOCOL, read, save, file_digest
from replay_line_regrasp import Kinematics, WORLD_TO_CLOTH, clamp_length
from run_nedo_robot_demo import arm_indices, ik, to_world, to_cloth, CLOTH_Z
from run_nedo_robot_four_layer import sheet, blend

RUN = ROOT/'outputs/line-v018b'
TOP = .085
WORKTOP = dict(visible_worktable=True,visible_edge_clamp=False,support_x_m=[-.315,.315],
               support_y_m=[-.32,.32],support_height_m=CLOTH_Z+TOP)
N = 12
FIRST_OPEN = 285
CLEAR = 396
REACH = 542
CLOSE = 560
RELEASE = 869
LAST = 969


class Rig(Kinematics):
    def __init__(self):
        row = next(r for r in read(DATA/'dataset.json')['episodes'] if r['name']==NAME)
        path = DATA/row['colliders']
        assert row['split']=='validation' and file_digest(path)==row['colliders_sha256']
        with np.load(path) as z:
            body=dict(z)
        self.seed = body['qpos'][0]
        super().__init__(path.parent,body,self.seed)
        self.arms = [arm_indices(self.mj,self.model,key) for key in 'AB']
        self.parts = []
        faces = np.split(body['body_faces'],body['body_face_offsets'][1:-1])
        for part,tri in zip(body['body_parts'],faces,strict=True):
            geom = int(part.split('/')[1])
            ids = np.unique(tri)
            local = (to_world(body['body_positions'][0,ids])-self.data.geom_xpos[geom])@self.data.geom_xmat[geom].reshape(3,3)
            self.parts.append((ids,geom,local))
        # Closed box with outward-facing triangles. The same surface is queried by each solver.
        x,y=WORKTOP['support_x_m'],WORKTOP['support_y_m']
        self.table = np.array([[i,j,k] for i in x for j in [TOP-.054,TOP] for k in y])
        from scipy.spatial import ConvexHull
        hull=ConvexHull(self.table)
        tri=hull.simplices.copy()
        a,b,c=self.table[tri].transpose(1,0,2)
        flip=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1)<0
        tri[flip]=tri[flip,::-1]
        self.vertices=body['body_positions'].shape[1]
        self.mesh=dict(body_faces=np.vstack((body['body_faces'],tri+self.vertices)).astype(np.int32),
                       body_face_offsets=np.r_[body['body_face_offsets'],len(body['body_faces'])+len(tri)],
                       body_parts=np.array(list(body['body_parts'])+['worktop/box']))

    def generate(self, goals,jaws,q0):
        q = q0.copy()
        positions=np.empty((len(goals),self.vertices+8,3),np.float32)
        positions[:,-8:]=self.table
        poses=[]
        for target,gap,vertices in zip(goals,jaws,positions,strict=True):
            for arm,point,opening in zip(self.arms,target,gap,strict=True):
                q[arm['q']]=ik(self.mj,self.model,self.data,arm,to_world(point),q[arm['q']])
                q[arm['finger']]=opening
            self.forward(q)
            for ids,g,local in self.parts:
                vertices[ids]=to_cloth(local@self.data.geom_xmat[g].reshape(3,3).T+self.data.geom_xpos[g])
            centers=[to_cloth(self.data.site_xpos[arm['site']]) for arm in self.arms]
            rot=WORLD_TO_CLOTH@self.data.site_xmat[self.arms[1]['site']].reshape(3,3)
            poses.append((q.copy(),centers,rot))
        qpos,tcp,rot=map(np.asarray,zip(*poses))
        return qpos,tcp,rot,positions


def arc(first,last,u,lift):
    path=first+(last-first)*u[:,None]
    path[:,1]+=lift*np.sin(np.pi*u)
    return path


def path_a(point):
    i=np.arange(LAST+1)
    park=np.array([.115,TOP+.18,.246])
    a=arc(point,np.array([-.144,TOP+.024,-.070]),blend(i,22,268),.128)
    a+=blend(i,304,CLEAR)[:,None]*np.array([.07,.16,-.18])
    goals=np.stack([a,np.broadcast_to(park,a.shape)],axis=1)
    b_gap=.024-.019*blend(i,REACH,CLOSE-2)+.019*blend(i,RELEASE,RELEASE+24)
    jaws=np.stack([.006+.018*blend(i,FIRST_OPEN-1,307),b_gap],axis=1)
    return goals,jaws


def prefix_rollout(data,body,model,length,feedback=None):
    from nedo_compact import FiveUpdateCloth
    from train_nedo_startup import capture_rollout
    sim=FiveUpdateCloth(data['rest'],data['faces'],data['targets'][:length],data['masks'][:length],model,
                        body_motion=(body['body_positions'][:length],body['body_faces']),
                        body_parts=body['body_parts'],body_surface_contacts=True)
    if feedback:
        import torch
        original=sim.solver.finish
        index=0
        def track(state):
            nonlocal index
            original(state)
            index+=1
            if index>=CLEAR:
                k=index+1
                feedback(k,state.positions.cpu().numpy().copy())
                if k<length:
                    sim.controls[k-1][2].body_next.copy_(torch.from_numpy(body['body_positions'][k]))
        sim.solver.finish=track
    return capture_rollout(sim,model,5,capture_update=True)


def setup(folder):
    from nedo_compact import load_optimizer
    from line_fold_validation import acquire
    ckpt=RUN/'step-009000.pt'
    net=load_optimizer(ckpt)
    rig=Rig()
    rest,faces,edges=sheet(N)
    axis=np.linspace(-.143,.143,N)
    rest[:,0],rest[:,2]=np.repeat(axis,N),np.tile(axis,N)
    rest[:,1]=TOP+.002
    a=(N-1)*N+2
    rest[:,1]+=.012*np.exp(-np.square(rest[:,[0,2]]-rest[a,[0,2]]).sum(1)/.00055)
    rest=rest.astype(np.float32)
    goals,jaws=path_a(rest[a]+[0,.006,0])
    seed=rig.seed.copy()
    q0,c0,r0,h0=rig.generate(goals[:CLEAR+1],jaws[:CLEAR+1],seed)
    time=np.arange(LAST+1)/300.
    masks=np.zeros((len(time),len(rest)),bool)
    masks[:FIRST_OPEN,a]=True
    targets=np.repeat(rest[None],len(time),axis=0)
    targets[:FIRST_OPEN,a]=rest[a]+(c0[:FIRST_OPEN,0]-c0[0,0])
    data=dict(rest=rest,faces=faces.astype(np.int32),edges=edges.astype(np.int32),targets=targets,masks=masks,
              active_grasp=masks.copy(),time_s=time,start=np.array(CLOSE),end=np.array(RELEASE-1))
    poses=prefix_rollout(data,rig.mesh|dict(body_positions=h0),net,CLEAR+1)
    for k in (0,90,180,270,310,CLEAR):
        p=poses[k]
        print('A phase',k,'height range',np.round((p[:,1].min()-TOP,p[:,1].max()-TOP),4),
              'xz extents',p.min(0)[::2].round(3),p.max(0)[::2].round(3),'A',p[a].round(4),flush=True)
    p=poses[-1]
    # Look for a stable, exposed point on the edge closest to arm B, only after A is clear.
    edge=np.arange(N-1,N*N,N)
    speed=np.linalg.norm(poses[-1,edge]-poses[-5,edge],axis=1)*75
    visible=np.array([not np.any((np.linalg.norm(p[:,[0,2]]-p[id,[0,2]],axis=1)<.012)&
                                 (p[:,1]>p[id,1]+.001)) for id in edge])
    eligible=visible&(p[edge,1]>TOP)&(speed<.18)
    print('edge',np.c_[edge,p[edge],speed,eligible].round(4),flush=True)
    if not eligible.any():
        raise RuntimeError('No stable edge above the table')
    # Prefer an exposed corner, where the jaw can straddle the boundary.
    score=np.linalg.norm(p[edge]-[-.145,TOP+.002,.15],axis=1)+.12*speed
    b=int(edge[np.argmin(np.where(eligible,score,np.inf))])
    point=p[b].astype(float)
    def extend(arr):
        return np.concatenate((arr,np.repeat(arr[-1:],LAST-CLEAR,axis=0)))
    body=rig.mesh|dict(qpos=extend(q0),body_positions=extend(h0),time_s=time)
    centers=extend(c0)
    data.update(grasp_ids=np.array([a,b]),center=centers[:,1],rotation=extend(r0),
                fingers=np.repeat(jaws[:,1,None],2,axis=1),a_tcp=centers[:,0],
                a_release=np.array(FIRST_OPEN),a_clear=np.array(CLEAR),table_y=np.array(TOP))
    velocity=np.zeros(3)
    def follow(k,p):
        nonlocal velocity
        aim=p[b].astype(float)
        aim[1]=TOP+.0092
        old=centers[k-1,1]
        delta=aim-old
        delta[1]+=.110*(1-blend(k,476,REACH))
        speed=clamp_length(delta/.012,1.15)*blend(k,CLEAR,CLEAR+30)
        velocity+=clamp_length(speed-velocity,18./300)
        request=old+velocity/300
        request[1]=max(TOP+.0092,request[1])
        q=body['qpos']
        centers[k,1],data['rotation'][k]=rig.move(request,q[k],q[k-1],jaws[k,1],body['body_positions'][k])
        if k%20==0 or k>=CLOSE-3:
            print('track',k, np.round((p[b]-centers[k,1])*1000,2),flush=True)
    pre=prefix_rollout(data,body,net,CLOSE+54,follow)
    np.testing.assert_array_equal(pre[:CLEAR+1],poses)
    for contact in range(CLOSE,len(pre)+1):
        check=data|{key:data[key].copy() for key in ('masks','targets','active_grasp')}
        check['start']=np.array(contact)
        grip=acquire(check,pre)
        if grip['distance_mm'] < 8:
            print('pad',contact,(data['rotation'][contact].T@(pre[contact-1,b]-centers[contact,1])*1000).round(2),round(grip['speed_m_s'],3))
        if grip['acquired']:
            break
    print('B selection',b,point,pre[contact-1,b],grip,flush=True)
    if not grip['acquired']:
        raise RuntimeError('Approach missed the measured cloth edge')
    data['start']=np.array(contact)
    settled=centers[contact,1].copy()
    end=settled.copy()
    end[0]=max(settled[0],-.13)
    end[2]=-.09
    end[1]=TOP+.031
    i=np.arange(contact+1,LAST+1)
    goals[contact+1:,1]=arc(settled,end,blend(i,contact+14,RELEASE-17),.126)
    goals[contact+1:,1]+=blend(i,RELEASE+20,LAST)[:,None]*[.03,.145,.198]
    q1,c1,r1,h1=rig.generate(goals[contact+1:],jaws[contact+1:],body['qpos'][contact])
    body['qpos'][contact+1:]=q1
    body['body_positions'][contact+1:]=h1
    centers[contact+1:]=c1
    data['rotation'][contact+1:]=r1
    data['targets'][:,b]=data['center']
    # Check all three phases, including the online approach between the IK batches.
    low=body['body_positions'][:,:-8]
    inside=(np.abs(low[:,:,0])<.315)&(np.abs(low[:,:,2])<.32)
    margin=np.where(inside,low[:,:,1]-TOP,np.inf).min()
    print('Tool/table vertex clearance (mm)',round(1000*float(margin),3),flush=True)
    if margin<0:
        raise ValueError('Panda collision mesh enters table')
    folder.mkdir(exist_ok=True,parents=True)
    save(folder/'controls.npz',**data)
    save(folder/'geometry.npz',**body)
    atomic(folder/'commands.json',dict(protocol=folder.name,case=NAME,source=file_digest(ckpt),
          geometry=file_digest(folder/'geometry.npz'),controls=file_digest(folder/'controls.npz'),
          fixture=WORKTOP,first_release=FIRST_OPEN,first_clear=CLEAR,b_search=CLEAR,b_close=contact,
          b_release=RELEASE,selected_vertex=b,grasp=grip))


if __name__=='__main__':
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=RUN/PROTOCOL)
    setup(parser.parse_args().folder)

"""Evaluate the free-flight center of mass against the discrete damped ballistic solution."""
import argparse
import math
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
import line_v019b as profile
from line_v017_common import atomic
from nedo_compact import FiveUpdateCloth, load_optimizer
from run_nedo_robot_four_layer import sheet
from train_nedo_startup import capture_rollout


def objective_checks():
    cfg=profile.LOSSES['response']
    x=torch.tensor([[0.,0.,0.],[.02,0.,0.],[.04,0.,0.]])
    edges=torch.tensor([[0,1],[1,2]])
    free=torch.tensor([False,True,True])
    targets=torch.stack([x,x+.001])
    def terms(y,valid=(True,True)):
        lengths=(y[edges[:,1]]-y[edges[:,0]]).norm(dim=-1)
        return profile.response_terms(x,y,free,edges,lengths,torch.tensor([.02,.02]),
                                      targets,np.asarray(valid),1,cfg)
    frozen=x.clone().requires_grad_()
    loss=terms(frozen)['transport']
    loss.backward()
    assert (frozen.grad[free]<0).all() and not frozen.grad[0].any()
    assert terms(x-.001)['transport']>loss>terms(x+.001)['transport']==0
    assert 'transport' not in terms(x,(False,True))
    stretched=x.clone()
    stretched[0,0]-=.05
    stretched.requires_grad_()
    e=terms(stretched)['edge_tail']
    e.backward()
    assert e>0 and stretched.grad[1,0]>0 and terms(x)['edge_tail']==0
    assert terms(x*.5)['edge_tail']>0
    assert profile.audit_motion(profile.parent.OUTPUT/'validation/v019-000250')['flags']==[]
    assert set(profile.audit_motion(profile.parent.OUTPUT/'validation/v019-003500')['flags'])=={
        'handoff/motion-loss','handoff/overstretch'}
    probe=torch.nn.Linear(3,2)
    origin=[p.detach().clone() for p in probe.parameters()]
    with torch.no_grad():
        probe.weight.add_(.1)
    assert profile.constrain_weights(probe,origin)>profile.RADIUS
    assert profile.constrain_weights(probe,origin)<=profile.RADIUS+1e-7


@torch.no_grad()
def evaluate(path):
    net=load_optimizer(path)
    rest,faces,_=sheet(13)
    rest=(rest*(.263/np.ptp(rest[:,0]))).astype('f')
    steps=30
    results=[]
    for a in [np.zeros(3)]+[s*axis for axis in np.eye(3) for s in (3.,-3.)]:
        sim=FiveUpdateCloth(rest,faces.astype('i'),np.repeat(rest[None],steps+1,axis=0),
            np.zeros((steps+1,len(rest)),bool),net,external_acceleration=a)
        cfg=sim.solver.model.config
        dt=cfg.dt
        mass=sim.solver.model.vertex_mass.detach().cpu().numpy().astype(float).reshape(-1)
        calls=[]
        hook=net.register_forward_hook(lambda *_:calls.append(1))
        try:
            poses=capture_rollout(sim,net,5,capture_update=False)
        finally:
            hook.remove()
        assert len(calls)==5*steps and len(poses)==steps+1 and np.isfinite(poses).all()
        predicted=(mass/mass.sum())@(poses.astype(float)-poses[0])*1000
        expected=np.zeros_like(predicted)
        v=np.zeros(3)
        for i in range(1,steps+1):
            v=math.exp(-cfg.damping_rate*dt)*v+dt*(a+[0.,-cfg.gravity,0.])
            expected[i]=expected[i-1]+v*dt*1000
        error=predicted-expected
        results.append(dict(a_m_s2=a.tolist(),calls=len(calls),predicted_mm=predicted[-1].tolist(),
            expected_mm=expected[-1].tolist(),rmse_mm=float(np.sqrt((error[1:]**2).sum(1).mean()))))
    return dict(sha256=profile.digest(path),dt=dt,steps=steps,cases=results,
        mean_rmse_mm=float(np.mean([c['rmse_mm'] for c in results])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step',type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    objective_checks()
    tag=f'step-{args.step:06d}' if args.step else 'initial'
    result=evaluate(profile.OUTPUT/(tag+'.pt'))
    atomic(profile.OUTPUT/'force-check'/(tag+'.json'),result)
    print(tag,result['mean_rmse_mm'],flush=True)

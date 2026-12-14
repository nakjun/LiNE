"""Supervision for known tabletop boundary conditions and moving gripper surfaces."""
import torch
import torch.nn.functional as F


def tabletop_loss(sim,x,y,v,dt):
    row=sim.table_test
    masses=sim.solver.model.vertex_mass
    w=(masses/masses.sum()).reshape(-1,1)
    velocity=((y-x)/dt)[:,::2]
    expected=torch.zeros_like(velocity)
    if row['kind']=='slide':
        # Coulomb deceleration for flat supported translation, never for hanging cloth.
        prior=v[:,::2].detach()
        speed=prior.norm(dim=1,keepdim=True).clamp_min(1e-7)
        expected=prior*(1-row['mu']*sim.solver.model.config.gravity*dt/speed).relu()
    diff=(velocity-expected)/.025
    com=(w*diff).sum(0)
    loss=F.smooth_l1_loss(com,torch.zeros_like(com))
    if row['kind'] in ('rest','slide','drop'):
        loss=loss+.25*F.smooth_l1_loss(diff,torch.zeros_like(diff))
    return loss


def finger_loss(sim,x,y,free):
    # Query at the terminal pose is already complete. Preserve this step's planes
    # across subsequent solver queries. Clipped edges also encode interior hits.
    query=sim.solver.body_query
    planes=query.all_planes
    ids=sim.finger_ids
    offset=len(x)
    points,normals,motion=(a[offset:].index_select(1,ids).detach() for a in
        (planes.collision_points,planes.collision_normals,planes.collision_displacement))
    def samples(p):
        return torch.cat([p[group].mean(1) for group in query.samples])[:,None]
    before,after=samples(x),samples(y)
    mobile=torch.cat([free[group].any(1) for group in query.samples])
    active=(normals.square().sum(-1)>.5)&mobile[:,None]
    gap=torch.stack([((before.lerp(after,t)-points+(1-t)*motion)*normals).sum(-1)
                     for t in (.25,.5,.75,1.)]).amin(0)
    # Penalize shallow near-misses and deeper intersection, with bounded slope.
    depth=((.001-gap[active])*1000).relu()
    top=depth.topk(min(8,depth.numel())).values
    return F.smooth_l1_loss(top,torch.zeros_like(top),reduction='sum')/max(1,top.numel())

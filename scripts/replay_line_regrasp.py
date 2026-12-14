"""Separate held-out LiNE replay: approach the moving cloth before taking the second grasp."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from line_grasp import Pinch
from line_v017_common import ROOT, DATA
from run_nedo_robot_demo import arm_indices, ik, to_world, to_cloth, OUTPUT as ROBOT

RUN = ROOT / 'outputs/line-v018b'
WORLD_TO_CLOTH = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def clamp_length(x, limit):
    return x * min(1., limit / max(1e-12, np.linalg.norm(x)))


def blend(s):
    s = np.clip(s, 0., 1.)
    return s*s*(3.-2.*s)


class Kinematics:
    """Update every B collider from its original local coordinates, including both fingers."""
    def __init__(self, rig, body, q):
        import mujoco as mj
        self.mj = mj
        xml = ET.parse(rig / 'workcell.xml')
        xml.find('compiler').set('meshdir', (ROBOT / 'menagerie/franka_emika_panda/assets').resolve().as_posix())
        self.model = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding='unicode'))
        self.data = mj.MjData(self.model)
        self.arm = arm_indices(mj, self.model, 'B')
        self.forward(q)
        self.parts = []
        for tag, faces in zip(body['body_parts'], np.split(body['body_faces'], body['body_face_offsets'][1:-1]), strict=True):
            name, geom = str(tag).split('/')
            geom = int(geom)
            assert self.model.body(self.model.geom_bodyid[geom]).name == name
            if name.startswith('B_'):
                ids = np.unique(faces)
                local = (to_world(body['body_positions'][0, ids]) - self.data.geom_xpos[geom]) @ self.data.geom_xmat[geom].reshape(3,3)
                self.parts.append((ids, geom, local))

    def forward(self, q):
        self.data.qpos[:] = q
        self.mj.mj_kinematics(self.model, self.data)
        site = self.arm['site']
        return to_cloth(self.data.site_xpos[site]), WORLD_TO_CLOTH @ self.data.site_xmat[site].reshape(3,3)

    def move(self, requested, q, prev, fingers, frame):
        arm = self.arm
        q[arm['q']] = ik(self.mj, self.model, self.data, arm, to_world(requested), prev[arm['q']])
        q[arm['finger']] = fingers
        return self.pose(q,frame)

    def pose(self, q, frame):
        center, rot = self.forward(q)
        for ids, geom, local in self.parts:
            frame[ids] = to_cloth(local @ self.data.geom_xmat[geom].reshape(3,3).T + self.data.geom_xpos[geom])
        return center, rot


def run(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from nedo_compact import load_optimizer, FiveUpdateCloth
    from nedo.state import Control
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    ckpt = RUN / f'step-{args.step:06d}.pt'
    net = load_optimizer(ckpt)
    name = args.case
    row = next(r for r in json.loads((DATA/'dataset.json').read_bytes())['episodes'] if r['name'] == name)
    assert row['split'] == 'validation' and row['stage'] == 3
    path = DATA / row['colliders']
    assert sha256(path.read_bytes()).hexdigest() == row['colliders_sha256']
    with np.load(DATA/row['episode']) as z, np.load(path) as b:
        cloth, body = dict(z), dict(b)
    targets, masks = cloth['targets'], cloth['masks']
    a, b = cloth['grasp_ids']
    active = cloth['active_grasp']
    start, end = np.flatnonzero(active[:,b])[[0,-1]]
    release_a = np.flatnonzero(active[:,a])[-1] + 1
    dt = float(cloth['time_s'][1])
    np.testing.assert_allclose(np.diff(cloth['time_s']), dt)
    qpos = body['qpos']
    hulls = body['body_positions']
    arm = Kinematics(path.parent, body, qpos[0])
    # Rotate about the vertical tool axis so the jaw gap follows the diagonal
    # edge of the corner. Recompute all affected hulls, including frame zero.
    qpos[0,arm.arm['q'][-1]] -= .60
    center, rot = arm.pose(qpos[0],hulls[0])
    np.testing.assert_allclose(center, targets[0,b], atol=1e-6)
    tcp = [center]
    baseline = RUN / 'validation' / f'v018b-{args.step:06d}' / f'{name}.npz'
    diagnostics = {}
    if baseline.exists():
        with np.load(baseline) as archive:
            old = archive['positions']
            diagnostics['old_gap_mm'] = float(1000*np.linalg.norm(old[start-1,b]-targets[start,b]))
            diagnostics['old_jump_mm'] = float(1000*np.linalg.norm(old[start,b]-old[start-1,b]))
    # The old B pins are never presented to the network. The support fixture is unchanged.
    masks[:,b] = False
    active[:,b] = False
    sim = FiveUpdateCloth(cloth['rest'], cloth['faces'], targets, masks, net,
                          body_motion=(hulls,body['body_faces']), body_parts=body['body_parts'],
                          body_surface_contacts=True)
    poses = [cloth['rest'].copy()]
    finish = sim.solver.finish

    def record(state):
        finish(state)
        poses.append(state.positions.cpu().numpy().copy())

    sim.solver.finish = record
    grip = Pinch(max_radius=.008, closed_gap=.0135)
    events = []
    speed = np.zeros(3)
    gap = float(qpos[0,arm.arm['finger']].mean())
    original_tcp = targets[:,b].copy()
    lock = None
    lock_at = None
    last_error = np.zeros(3)
    missed = False
    controls = sim.controls

    def feedback():
        nonlocal center, rot, speed, gap, lock, lock_at, last_error, missed
        fixed_cache = {}
        for k, (_, _, control) in enumerate(controls,1):
            point = poses[-1][b].astype(float)
            # B starts open around its corner. Follow its initial descent before A swings.
            if lock is None:
                # Aim for the distal end of the pads so the sheet can exit downwards.
                goal = point + [0.,.0065 * blend(k/18),0.]
                if k >= release_a and not missed:
                    missed = True
                    events.append(dict(frame=k, event='miss'))
                if missed:
                    goal = center
            else:
                # Hold the corner while A folds, then lift and pull with B.
                s = blend((k-lock_at)/max(start-lock_at,1))
                goal = lock + s*(original_tcp[k]-lock)
            feed = (point-poses[-2][b])/dt if k>1 and lock is None else np.zeros(3)
            desired_speed = clamp_length(feed+(goal-center) / (.012 if lock is None else .022), 1.15)
            speed += clamp_length(desired_speed-speed, 14.*dt)
            requested = center + dt*speed
            closing = lock is not None or np.linalg.norm(point-center) < .014
            goal_gap = .005 if closing and not missed and k <= end else .0235
            gap += float(np.clip(goal_gap-gap,-.20*dt,.20*dt))
            center, rot = arm.move(requested, qpos[k], qpos[k-1], gap, hulls[k])
            tcp.append(center)
            error = point-center
            rel = float(np.linalg.norm(error-last_error)/dt)
            last_error = error
            if lock is None and not missed:
                if grip.observe(point,center,rot,qpos[k,arm.arm['finger']],rel):
                    lock, lock_at = center.copy(), k
                    events.append(dict(frame=k,event='pinch',distance_mm=float(np.linalg.norm(error)*1000),
                                       relative_speed_m_s=rel, jaw_mm=1000*2*(gap+grip.pad_inset)))
                    print(events[-1],flush=True)
                elif k % 30 == 0:
                    print(k,'gap mm',np.round(error*1000,1),'speed',round(rel,3),'jaw',round(gap*2000,1),flush=True)
            if k == end+1 and lock is not None:
                grip.release()
                events.append(dict(frame=k,event='release'))
            if missed:
                # Abort the handoff; do not attach a distant vertex or report a successful fold.
                raise RuntimeError(f'No pinch before A release; no B attachment. Last error (m): {error}')
            if grip.offset is not None:
                masks[k,b] = active[k,b] = True
                targets[k,b] = grip.target(center,rot)
            key = masks[k].tobytes()
            if key not in fixed_cache:
                fixed = torch.tensor(masks[k],device='cuda')
                fixed_cache[key] = fixed, fixed.nonzero().flatten()
            fixed, ids = fixed_cache[key]
            control.body_next.copy_(torch.from_numpy(hulls[k]))
            pins = torch.tensor(targets[k,masks[k]],device='cuda')
            yield fixed, ids, Control(control.body_current, control.body_next, pins)

    class Stream:
        def __iter__(self):
            return feedback()
        def __len__(self):
            return len(controls)

    sim.controls = Stream()
    try:
        sim.run(net,5,capture_update=True)
    finally:
        sim.controls = controls
        sim.solver.finish = finish
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/'events.json').write_text(json.dumps(events,indent=2))
    pos = np.stack(poses)
    assert pos.shape == targets.shape and np.isfinite(pos).all()
    np.testing.assert_allclose(pos[masks],targets[masks],atol=1e-6)
    assert lock_at < release_a and np.linalg.norm(pos[lock_at,b]-pos[lock_at-1,b]) < 1e-6
    report = dict(case=name, step=args.step, sha256=sha256(ckpt.read_bytes()).hexdigest(), calls=5,
                  arm_a_release=int(release_a), old_arm_b_start=int(start), events=events, **diagnostics,
                  new_jump_mm=float(1000*np.linalg.norm(pos[lock_at,b]-pos[lock_at-1,b])),
                  peak_hold_step_mm=float(1000*np.linalg.norm(np.diff(pos[lock_at:end+1,b],axis=0),axis=1).max()),
                  hold_error_mm=float(1000*np.linalg.norm(pos[masks]-targets[masks],axis=1).max()),
                  peak_tcp_speed=float(np.linalg.norm(np.diff(tcp,axis=0),axis=1).max()/dt),
                  control_sha256=sha256(qpos.tobytes()+targets.tobytes()+masks.tobytes()).hexdigest())
    np.savez_compressed(args.out/'trajectory.npz', **cloth, positions=pos, qpos=qpos, tcp=np.array(tcp))
    print(report,flush=True)
    if args.audit:
        from robot_cloth_contact import audit_robot_contact
        from run_nedo_robot_four_layer import audit_reference
        from check_nedo_fold import ipc
        ipc.set_logger_level(ipc.LoggerLevel.error)
        robot = audit_robot_contact(pos,cloth['faces'],cloth['edges'],body,masks)
        self_contact = audit_reference(pos,cloth['rest'],cloth['faces'],cloth['edges'])
        report.update(robot_paths=len(robot['unsafe_frame_paths']),self_paths=len(self_contact['unsafe_committed_frame_segments']))
        (args.out/'audit.json').write_text(json.dumps(dict(robot=robot,cloth=self_contact),indent=2))
    (args.out/'result.json').write_text(json.dumps(report,indent=2))
    print('done',report,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step',type=int,default=9000)
    p.add_argument('--case',default='sequential-fold-validation-00-01')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/line-regrasp')
    p.add_argument('--audit',action='store_true')
    run(p.parse_args())

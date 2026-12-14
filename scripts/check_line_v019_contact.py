"""Attribute unsafe tabletop paths by arm and collision geometry, keeping gripped vertices."""
import argparse
from pathlib import Path
import numpy as np

from line_fold_validation import ROOT, PROTOCOL, inputs_for, file_digest, read, atomic

RUN = ROOT/'outputs/line-v018b'
FOLDER = RUN/PROTOCOL


def audit(path):
    from robot_cloth_contact import audit_robot_contact
    from check_nedo_fold import ipc
    ipc.set_logger_level(ipc.LoggerLevel.error)
    x,body = inputs_for(RUN)
    meta = read(path.with_suffix('.json'))
    if meta['commands']!=read(FOLDER/'commands.json') or file_digest(path)!=meta['trajectory_sha256']:
        raise ValueError('Replay differs from signed commands')
    with np.load(path) as z:
        p,masks = z['positions'],z['masks']
    groups = {}
    for i,name in enumerate(body['body_parts']):
        if name.startswith('worktop/'):
            continue
        group = name[0]+('_fingers' if 'finger' in name else '_hand_links')
        groups.setdefault(group,[]).append(i)
    faces = np.split(body['body_faces'],body['body_face_offsets'][1:-1])
    results = {}
    unique = set()
    for group,indices in groups.items():
        triangles = [faces[i] for i in indices]
        parts = body | dict(body_parts=body['body_parts'][indices], body_faces=np.concatenate(triangles),
                            body_face_offsets=np.cumsum([0]+list(map(len,triangles))))
        info = audit_robot_contact(p,x['faces'],x['edges'],parts,masks)
        unsafe = info['unsafe_frame_paths']
        unique.update(unsafe)
        pin = x['grasp_ids'][0 if group.startswith('A') else 1]
        held = sum(bool(masks[k-1,pin] or masks[k,pin]) for k in unsafe)
        results[group] = dict(paths=len(unsafe),during_grasp=held,ungrasped=len(unsafe)-held,
                              interior_frames=len(info['interior_vertex_frames']),
                              surface_frames=len(info['surface_intersection_frames']),indices=unsafe)
    if len(unique)!=meta['stats']['robot_paths']:
        raise ValueError('Group union differs from original IPC count')
    out = dict(sha256=meta['sha256'],trajectory_sha256=meta['trajectory_sha256'],
               controls=meta['commands']['controls'],paths=len(unique),
               grasp=meta['stats']['grasp'],parts=results)
    atomic(ROOT/'outputs/line-v019/contacts'/(meta['trajectory_sha256']+'.json'),out)
    print(path.name,{name:(s['paths'],s['during_grasp'],s['interior_frames']) for name,s in results.items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='*',type=Path,default=[FOLDER/'baseline.npz',FOLDER/'009000.npz'])
    for path in parser.parse_args().paths:
        audit(path)

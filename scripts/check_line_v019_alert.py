"""Read-only, per-scene comparison of every completed v0.19 validation against LiNE v0.14C."""
import hashlib
import json
import math
from pathlib import Path

RUN = Path(__file__).resolve().parents[1] / 'outputs/line-v019'
BASE = '56da2b4f068a9059cf875c26ed00c7df5b0d9c2d00e4d346f6d8c9d56a1a30e2'
FOLD = 'sequential-fold-validation-00-01'
SCENES = {'hang-release-validation-00-01', 'handoff-validation-00-01', FOLD}
COMMON = ('audited_rmse_mm', 'self_paths', 'self_poses', 'robot_paths',
          'grasp_peak_mm', 'jitter_acceleration_rms_m_s2')


def read(path):
    return json.loads(path.read_bytes())


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError('missing or invalid measurement')
    return x


def compare(decision, baseline):
    if (baseline['config']['sha256'] != BASE or set(decision['cases']) != SCENES
            or set(baseline['cases']) != SCENES or set(decision['baseline_overrides']) != {FOLD}
            or decision['fold_protocol'] != 'table-fold-v2'):
        raise ValueError('unexpected baseline, scenes or protocol')
    old = baseline['cases'] | decision['baseline_overrides']
    physics = decision['physics']
    if (physics['sha256'] != decision['checkpoint_sha256'] or physics['updates'] != 5
            or set(physics['cases']) != {'rest','drop','slide_x','slide_neg_z'}):
        raise ValueError('incomplete physics validation')
    blocked = list(decision['regressions'])
    blocked.extend(x for x in physics['diagnostic_flags'] if x not in blocked)
    pairs = {}
    for name, row in decision['cases'].items():
        ref = old[name]
        if not (0 < row['audited_frames'] == ref['audited_frames'] <= row['reference_frames'] == ref['reference_frames']):
            raise ValueError('unmatched reference coverage')
        keys = list(COMMON)
        if name == FOLD:
            if (row['protocol'] != ref['protocol'] or row['protocol'] != decision['fold_protocol']
                    or not row['command_sha256'] or row['command_sha256'] != ref['command_sha256']):
                raise ValueError('different robot commands')
            if row['grasp']['acquired'] is not True:
                blocked.append('B missed grasp')
            keys += ['table_paths','table_depth_mm','dual_grasp_frames']
        for flag, metric in [('final_reference_valid','final_mm'),('full_reference_valid','rollout_mm')]:
            if row[flag] != ref[flag]:
                raise ValueError('reference validity differs')
            if ref[flag] is True:
                keys.append(metric)
        values = {k:[number(d[k]) for d in (ref,row)] for k in keys}
        for k in ('max_mm','final_rmse_mm'):
            values['repeat_'+k] = [max(number(v[k]) for v in d['repeatability']) for d in (ref,row)]
        pairs[name] = values
        for key, (a,b) in values.items():
            if not (b < a or a == b == 0):
                blocked.append(name.split('-validation')[0]+'/'+key)
    return blocked, pairs


def scan(run=RUN):
    root = run/'validation'
    baseline = read(root/'baseline/summary.json')
    result = dict(completed=(run/'completion.json').is_file(), pending=[], rejected=[], matches=[])
    for path in sorted(root.glob('decision-*.json')):
        try:
            data = read(path)
            step = int(path.stem.split('-')[1])
            digest = hashlib.sha256((run/f'step-{step:06d}.pt').read_bytes()).hexdigest()
            if step != data['step'] or digest != data['checkpoint_sha256']:
                raise ValueError('checkpoint mismatch')
            blocked, pairs = compare(data,baseline)
            if blocked:
                result['rejected'].append(dict(step=step, reasons=blocked))
            else:
                result['matches'].append(dict(step=step,sha256=digest,metrics=pairs,
                    marker=('LiNE019B-' if run.name=='line-v019b' else 'LiNE019-')+digest[:16]))
        except (ValueError,KeyError,TypeError,OSError) as exc:
            result['pending'].append([path.name,str(exc)])
    return result


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--v019b',action='store_true')
    args=parser.parse_args()
    print(json.dumps(scan(RUN.with_name('line-v019b') if args.v019b else RUN),ensure_ascii=False,allow_nan=False))

"""Continue the selected LiNE-C weights on prediction prefixes with audited VBD targets."""
import json
import math
from functools import lru_cache
from shutil import copy2

import numpy as np
import torch

import line_v018 as parent
from line_mixed_data import digest
from line_v017_common import DATA, PRIOR, ROOT

OUTPUT = ROOT / 'outputs/line-v018b'
LOCAL = parent.LOCAL
ScratchCache = parent.ScratchCache
VERSION = 'v0.18B'
SEED = 18019
SOURCE = parent.OUTPUT / 'step-013000.pt'
SOURCE_STEP = 13000
STAGES = [
    dict(id=1, name='짧은 예측 안정화', updates=2000, horizon=8, prefix=8, mix=[.4,.4,.2]),
    dict(id=2, name='자기접촉·누적 오차', updates=15000, horizon=8, prefix=32, mix=[.3,.5,.2]),
    dict(id=3, name='로봇·외부 접촉', updates=20000, horizon=16, prefix=48, mix=[.2,.3,.5]),
]
LOSSES = parent.LOSSES | dict(balanced_objective=parent.LOSSES['balanced_objective'] | dict(
    pose_scale_mm=5., motion_scale_mm=1., terminal_weight=1., center_weight=1., center_scale_mm=3.))


def rate(step):
    return 3e-7 + 1.35e-6 * (1 + math.cos(math.pi * (step - 1) / 36999))


def initial_state():
    evidence = json.loads((parent.OUTPUT/'validation/decision-013000.json').read_text())
    checksum = digest(SOURCE)
    state = torch.load(SOURCE, weights_only=True, map_location='cpu')
    if (checksum != evidence['checkpoint_sha256'] or evidence['step'] != SOURCE_STEP
            or state['version'] != parent.VERSION or state['training_steps'] != SOURCE_STEP
            or state['initialization'] != 'adaptive' or state['physical_iterations'] != 5
            or state['dat'] or not state['deterministic_energy'] or not state['from_scratch']
            or 'optimizer' in state):
        raise ValueError('Incorrect v0.18 source weights')
    return state | dict(version=VERSION, seed=SEED, from_scratch=False, source_step=SOURCE_STEP,
                        source_sha256=checksum, training_steps=0, stage=1)


def manifest():
    (OUTPUT/'data').mkdir(parents=True, exist_ok=True)
    for name in ('manifest.json', 'vto-source-tree.json'):
        copy2(parent.OUTPUT/'data'/name, OUTPUT/'data'/name)
    return json.loads((OUTPUT/'data/manifest.json').read_text())


def verify_assets(data):
    parent.verify_assets(data)
    refs = json.loads((PRIOR/'references/manifest.json').read_text())['config']
    robots = [r for r in data['episodes'] if r['kind']=='robot_source']
    if (digest(OUTPUT/'data/manifest.json') != initial_state()['data_sha256']
            or digest(DATA/'dataset.json') != refs['dataset_sha256']
            or {r['name'] for r in robots} != set(refs['training'])
            or set(refs['training']) & set(refs['selection']+refs['confirmation'])):
        raise ValueError('Training sources or split changed')
    for row in robots:
        if row['source']['split'] != 'train':
            raise ValueError('Held-out robot episode')
        for stage in STAGES:
            for mode in range(3):
                window_pool(row, stage, mode)


@lru_cache(None)
def _pool(name, episode_path, starts, horizon, prefix):
    with np.load(PRIOR/'references'/f'{name}.npz') as ref, np.load(DATA/episode_path) as cloth:
        valid = ref['valid']
        # Reject a newly imposed grip far from the preceding training reference.
        acquired = cloth['masks'][1:] & ~cloth['masks'][:-1]
        jumps = np.linalg.norm(cloth['targets'][1:]-ref['positions'][:-1], axis=-1)
        safe = valid[1:] & valid[:-1] & ~np.any(acquired & (jumps > .02), axis=1)
    # Preserve all nine sources, even when a source has only a short valid interval.
    for length in sorted({horizon, 8}, reverse=True):
        for warm in range(prefix, -1, -4):
            total = length + warm
            eligible = [i for i in starts if i+total <= len(safe) and safe[i:i+total].all()]
            if eligible:
                return eligible, length, warm
    raise ValueError(f'No uninterrupted training interval for {name}')


def window_pool(row, stage, mode):
    return _pool(row['name'], row['source']['episode'], tuple(row['general']),
                 stage['horizon'], (0, stage['prefix']//2, stage['prefix'])[mode])

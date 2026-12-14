"""Test each auxiliary gradient on a training window without updating weights."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json
import torch
import line_v019 as profile
from line_v017_common import atomic
from train_line_v014c import differentiable_window
from nedo_compact import load_optimizer


def main():
    torch.set_num_threads(1)
    out=profile.OUTPUT
    model=load_optimizer(out/'initial.pt')
    manifest=json.loads((out/'data/manifest.json').read_bytes())
    cache=profile.ScratchCache(model,profile.LOCAL)
    rows=[json.loads(line) for line in (out/'train.jsonl').read_text().splitlines()]
    report={}
    for key in ('finger','table'):
        w=next(w for row in rows for w in row['windows'] if w['objectives'].get(key,0)>0)
        if key=='table':
            r=next(t for t in manifest['table_train'] if t['name']==w['episode'])
            ep=cache.tabletop(r,w['horizon'])
            target=valid=None
        else:
            r=next(t for t in manifest['episodes'] if t['name']==w['episode'])
            ep,target,valid=cache.get(r)
        def gradient(enabled):
            weights=profile.LOSSES.copy()
            if not enabled:
                weights[key+'_weight']=0.
            model.zero_grad(set_to_none=True)
            loss,_,p=differentiable_window(ep,model,w['start']+w['prefix_steps'],w['horizon'],True,
                roll_in_from=w['start'] if w['prefix_steps'] else None,activation_checkpointing=True,
                targets=target,target_valid=valid,**weights)
            loss.backward()
            grad=torch.cat([v.grad.flatten() for v in model.parameters() if v.grad is not None])
            return loss.item(),p.detach(),grad
        base,x,g0=gradient(False)
        loss,y,g1=gradient(True)
        assert torch.equal(x,y) and torch.isfinite(g1).all() and loss>base and (g1-g0).norm()>0
        report[key]=dict(episode=r['name'],start=w['start'],loss_delta=loss-base,
                         gradient_delta_l2=float((g1-g0).norm()),forward_max_difference_mm=0.)
    atomic(out/'gradient-check.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()

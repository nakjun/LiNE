"""Check full-resolution adaptive candidate parity, gradients, contacts and training-only starts."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import gc
import json
import torch
import numpy as np
import line_v018 as run
import check_line_v017b as suite
from check_line_v017c import unit_checks
from line_v017_common import atomic
from line_mixed_data import digest, PublicEpisodes
from train_line_v014c import save_pt, differentiable_window
from nedo_compact import load_optimizer


def main():
    import argparse
    global run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--v019',action='store_true')
    parser.add_argument('--v019b',action='store_true')
    args = parser.parse_args()
    args.v019 = args.v019 or args.v019b
    refine = args.refine or args.v019
    if args.v019b:
        import line_v019b as run
    elif args.v019:
        import line_v019 as run
    elif refine:
        import line_v018b as run
    torch.set_num_threads(1)
    torch.manual_seed(run.SEED)
    out = run.OUTPUT
    if (out/"resume.pt").exists():
        raise ValueError("Preflight is for a fresh experiment only")
    report = dict(passed=False, cases={}, unit_checks=unit_checks())
    atomic(out/"preflight.json",report)
    manifest = run.manifest()
    run.verify_assets(manifest)
    report["data_sha256"] = digest(out/"data/manifest.json")
    save_pt(out/"initial.pt",run.initial_state() if refine else run.scratch())
    report["initial_sha256"] = digest(out/"initial.pt")
    model = load_optimizer(out/"initial.pt")
    expected = 'inertial' if args.v019 else 'adaptive'
    assert model.initialization == expected and model.physical_iterations == 5
    suite.LOSSES = run.LOSSES
    public = PublicEpisodes(model)
    rng = np.random.default_rng(run.SEED)
    largest = max(range(15),key=lambda i:len(public.dataset.garments[public.names[i]]['rest_pos']))
    for index in range(16):
        h = 1 if index < 15 else 16
        episode, meta = public.sample(index if index<15 else largest,h,rng)
        assert episode.sim.solver.config.initialization == expected
        result = suite.check(episode,model,h,parity=index in (0,15))
        key = meta["garment"] if index<15 else "largest-16"
        report["cases"][key] = result | meta
        print(key, result, flush=True)
        atomic(out/"preflight.json",report)
        del episode
        gc.collect()
        torch.cuda.empty_cache()
    cache = run.ScratchCache(model,run.LOCAL)
    if args.v019:
        for row in manifest['table_train']:
            ep=cache.tabletop(row,8)
            metrics=[]
            report['cases'][row['name']]=suite.check(ep,model,8,parity=True,objective_metrics=metrics)
            assert len(metrics)==8 and all('table' in m for m in metrics)
            report['cases'][row['name']]['table']=sum(m['table'] for m in metrics)/8
            del ep
        atomic(out/"preflight.json",report)
    for joint in (False,True):
        row = next(r for r in manifest["episodes"] if r["kind"]=="synthetic" and bool(r["joint"])==joint)
        episode,_,_ = cache.get(row)
        report["cases"][row["name"]] = suite.check(episode,model,8,parity=True)
    row = manifest["episodes"][0]
    episode, targets, valid = cache.get(row)
    start = row["general"][1]
    horizon, warm = 8, 0
    if refine:
        choices, horizon, warm = run.window_pool(row, run.STAGES[-1], 2)
        start = choices[1]
        report["source_sha256"] = run.digest(run.SOURCE)
    objectives = []
    calls = []
    hook = model.register_forward_hook(lambda *_: calls.append(torch.is_grad_enabled()))
    loss,_,final = differentiable_window(episode,model,start+warm,horizon,True,targets=targets,target_valid=valid,
        roll_in_from=start,
        objective_metrics=objectives,activation_checkpointing=True,**run.LOSSES)
    hook.remove()
    assert sum(calls)==5*horizon and len(calls)==5*(horizon+warm)
    if refine:
        assert any(x.get('center',0)>0 for x in objectives)
        if args.v019:
            pad=[x['finger'] for x in objectives if 'finger' in x]
            assert len(pad)==horizon and np.isfinite(pad).all()
            report['finger_loss']=sum(pad)/horizon
        assert sum(x.get('shape_frames',0) for x in objectives)==horizon
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(x.get("shape_frames",0)>0 for x in objectives)
    model.zero_grad(set_to_none=True)
    from nedo.state import State
    from train_line_v014c import configure_step
    x,v,h,prev = episode.state[start]
    state = State(x,v,previous_velocity=prev,history=h)
    solver = episode.sim.solver
    with torch.no_grad():
        for control in episode.sim.controls[start:start+warm+horizon]:
            _, command = configure_step(solver,control)
            solver.prepare(state,command)
            for _ in range(5):
                solver.accept(state,solver.iterate(state,command,compute_energy=False))
            solver.finish(state)
    difference = float((final.detach()-state.positions).abs().max()*1000)
    assert difference < .001, difference
    report["robot_start"] = dict(name=row["name"], frame=start,max_difference_mm=difference,
                                 prefix=warm, horizon=horizon, calls=len(calls))
    flight = cache.release(row,start,8)
    free = []
    report["cases"]["flight"] = suite.check(flight,model,8,parity=True,free_flight_frames=free)
    assert len(free)==8 and all(free)
    if args.v019b:
        assert any('transport' in m for m in objectives) and any('edge_tail' in m for m in objectives)
        for i,acc in enumerate(run.ACCELERATIONS):
            flight=cache.release(row,start,8,acc)
            metrics=[]
            report['cases'][f'force-{i}']=suite.check(flight,model,8,parity=True,objective_metrics=metrics)
            assert len(metrics)==8 and all(m['flight_frames'] and np.isfinite(m['force']) for m in metrics)
            report['cases'][f'force-{i}'].update(acceleration=acc,force_loss=sum(m['force'] for m in metrics)/8)
    report["passed"] = True
    atomic(out/"preflight.json",report)
    print(run.VERSION, "preflight passed", report["robot_start"],flush=True)


if __name__ == "__main__":
    main()

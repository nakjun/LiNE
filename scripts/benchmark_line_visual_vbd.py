"""Replay shared-contact VBD on the exact LiNE v0.19B bimanual holdout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from benchmark_line_v014c import common_robot_setup, save_array
from check_nedo_fold import ipc
from cloth_benchmark.shared_vbd import attach_shared_vbd
from nedo_compact import FiveUpdateCloth, IterativeCloth, load_optimizer
from robot_cloth_contact import audit_robot_contact
from run_nedo_fold import WEIGHTS
from run_nedo_robot_four_layer import audit_reference, stack_summary
from train_nedo_startup import capture_rollout

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/line-v019b/test-500"
CASE = "robot-square"
SOURCE = RUN / "evaluation" / CASE
OUT = RUN / "vbd-shared5" / CASE
SWEEPS = 5


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def compare(teacher, geo, archived, inputs):
    """Time all three solvers in one session, rotating their order between trials."""
    selected = RUN.parent / "step-000500.pt"
    for path, key in ((selected, "checkpoint_sha256"), (WEIGHTS, "nedo_sha256")):
        if sha256(path.read_bytes()).hexdigest() != archived[key]:
            raise ValueError(f"Unexpected checkpoint: {key}")
    network = load_optimizer(selected)
    args = (teacher.rest, teacher.faces, teacher.targets, teacher.masks)
    options = dict(body_motion=(geo["body_positions"], geo["body_faces"]), body_surface_contacts=True)
    student = FiveUpdateCloth(*args, network, body_parts=geo["body_parts"], **options)
    vbd = attach_shared_vbd(IterativeCloth(*args, **options))
    solvers = {"teacher10": (teacher, None, 10), "vbd": (vbd, None, SWEEPS), "student": (student, network, 5)}
    order = list(solvers)
    result = dict(**inputs, gpu=archived["gpu"], warp=wp.__version__, torch=str(torch.__version__),
                  scene=CASE, hz=300, warmup_steps=90, order=[], timings={k: [] for k in order},
                  colliders_sha256=archived["robot_contact"]["colliders_sha256"],
                  checkpoint_sha256=archived["checkpoint_sha256"], nedo_sha256=archived["nedo_sha256"])
    for key, (sim, model, count) in solvers.items():
        controls = sim.controls
        sim.controls = controls[:90]
        sim.run(model, count, capture_update=key != "vbd")
        sim.controls = controls
        print("Warm-up complete", key, flush=True)
    for i in range(3):
        result["order"].append(order[i:] + order[:i])
        for key in result["order"][-1]:
            sim, model, count = solvers[key]
            ms, _ = sim.run(model, count, capture_update=key != "vbd")
            assert len(ms) == inputs["physics_steps"] and np.isfinite(ms).all()
            save_array(OUT / f"paired-{key}-{i}.npy", ms)
            timing = dict(p95_ms=float(np.quantile(ms, .95)), total_ms=float(ms.sum()))
            result["timings"][key].append(timing)
            print(i+1, key, timing, flush=True)
    (OUT / "paired.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


def run(paired):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(exist_ok=True, parents=True)
    archived = json.loads((SOURCE / "input.json").read_bytes())
    report = json.loads((ROOT / "docs/benchmarks/v0.19b-500/results.json").read_bytes())
    published = report["cases"][CASE]
    sim, geo, meta = common_robot_setup(CASE)
    inputs = dict(mesh_sha256=digest(sim.rest, sim.faces), control_sha256=digest(sim.targets, sim.masks),
                  physics_steps=len(sim.controls), vertices=len(sim.rest))
    for key, value in inputs.items():
        if value != archived[key] or value != published[key]:
            raise ValueError(f"Input mismatch: {key}")
    with np.load(SOURCE / "input.npz") as original:
        for key in ("body_positions", "body_faces", "qpos", "active_grasp", "time_s"):
            np.testing.assert_array_equal(geo[key], original[key])
    colliders = meta["robot_contact"]["colliders_sha256"]
    assert colliders == published["robot_contact"]["colliders_sha256"]
    assert torch.cuda.get_device_name() == archived["gpu"] == report["setup"]["gpu"]
    assert archived["repeats"] == 3 and archived["warmup_steps"] == 90
    print("Verified all shared inputs", flush=True)
    if paired:
        return compare(sim, geo, archived, inputs)
    attach_shared_vbd(sim)
    controls = sim.controls
    sim.controls = controls[:90]
    sim.run(None, SWEEPS, dat=True)
    sim.controls = controls
    print("Warm-up complete", flush=True)
    results = dict(**inputs, scene=CASE, gpu=archived["gpu"], warp=wp.__version__,
                   torch=str(torch.__version__), colliders_sha256=colliders,
                   warmup_steps=90, solver="Newton VBD with NeDO contact and DAT",
                   sweeps=SWEEPS, substeps=1, hz=300, runs=[])
    for i in range(3):
        ms, _ = sim.run(None, SWEEPS, dat=True)
        assert len(ms) == len(controls) and np.isfinite(ms).all()
        save_array(OUT / f"timing-{i}.npy", ms)
        results["runs"].append(dict(p95_ms=float(np.quantile(ms, .95)), total_ms=float(ms.sum())))
        print("Timing", i + 1, results["runs"][-1], flush=True)
    results["p95_ms"] = float(np.median([row["p95_ms"] for row in results["runs"]]))
    (OUT / "timing.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    poses = capture_rollout(sim, None, SWEEPS, capture_update=False)
    assert np.isfinite(poses).all() and len(poses) == len(controls) + 1
    save_array(OUT / "capture.npy", poses)
    print("Saved capture", flush=True)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    own = audit_reference(poses, sim.rest, sim.faces, sim.edges)
    body = audit_robot_contact(poses, sim.faces, sim.edges, geo, sim.masks)
    mask = geo["active_grasp"]
    results.update(positions_sha256=digest(poses), final_stack=stack_summary(poses[-1], sim.faces, False),
                   peak_grasp_error_mm=float(1000*np.linalg.norm((poses-sim.targets)[mask],axis=-1).max(initial=0)),
                   self_poses=len(own["pose_intersections_frames"]), robot_poses=len(body["penetrating_frames"]),
                   self_paths=own["unsafe_committed_frame_segments"], robot_paths=body["unsafe_frame_paths"])
    results["unsafe_paths"] = len(set(results["self_paths"]) | set(results["robot_paths"]))
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    print("Complete", results["unsafe_paths"], results["final_stack"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true", help="Interleaved three-way timing only")
    run(parser.parse_args().paired)

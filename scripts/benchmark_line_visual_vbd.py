"""Replay shared-contact VBD on the exact LiNE v0.19B holdouts."""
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
SWEEPS = 5


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def compare(teacher, geo, archived, inputs, case, out, replay):
    """Time all three solvers in one session, rotating their order between trials."""
    selected = RUN.parent / "step-000500.pt"
    for path, key in ((selected, "checkpoint_sha256"), (WEIGHTS, "nedo_sha256")):
        if sha256(path.read_bytes()).hexdigest() != archived[key]:
            raise ValueError(f"Unexpected checkpoint: {key}")
    network = load_optimizer(selected)
    args = (teacher.rest, teacher.faces, teacher.targets, teacher.masks)
    options = (dict(body_motion=(geo["body_positions"], geo["body_faces"]), body_surface_contacts=True)
               if "body_positions" in geo else {})
    student = FiveUpdateCloth(*args, network, body_parts=geo.get("body_parts"), **options)
    vbd = attach_shared_vbd(IterativeCloth(*args, **options))
    solvers = {"teacher10": (teacher, None, 10), "vbd": (vbd, None, SWEEPS), "student": (student, network, 5)}
    order = list(solvers)
    result = dict(**inputs, gpu=archived["gpu"], warp=wp.__version__, torch=str(torch.__version__),
                  scene=case, hz=300, warmup_steps=90, order=[], timings={k: [] for k in order},
                  colliders_sha256=(archived["robot_contact"] or {}).get("colliders_sha256"),
                  checkpoint_sha256=archived["checkpoint_sha256"], nedo_sha256=archived["nedo_sha256"])
    for key, (sim, model, count) in solvers.items():
        controls = sim.controls
        sim.controls = controls[:90]
        sim.run(model, count, capture_update=key != "vbd")
        sim.controls = controls
        print("Warm-up complete", key, flush=True)
    if replay:
        return solvers
    for i in range(3):
        result["order"].append(order[i:] + order[:i])
        for key in result["order"][-1]:
            sim, model, count = solvers[key]
            ms, _ = sim.run(model, count, capture_update=key != "vbd")
            assert len(ms) == inputs["physics_steps"] and np.isfinite(ms).all()
            save_array(out / f"paired-{key}-{i}.npy", ms)
            timing = dict(p95_ms=float(np.quantile(ms, .95)), total_ms=float(ms.sum()))
            result["timings"][key].append(timing)
            print(i+1, key, timing, flush=True)
    (out / "paired.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    return solvers


def run(case, paired, suite, replay):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    report = json.loads((ROOT / "docs/benchmarks/v0.19b-500/results.json").read_bytes())
    published = report["cases"][case]
    source = RUN / Path(published["gif"]).parent
    out = RUN / "vbd-shared5" / case
    out.mkdir(exist_ok=True, parents=True)
    conf = report["setup"]
    metadata = source / "input.json"
    original = json.loads((metadata if metadata.exists() else source / "metrics.json").read_bytes())
    archived = dict(gpu=conf["gpu"], repeats=conf["repeats"], warmup_steps=original["warmup_steps"],
                    checkpoint_sha256=conf["methods"]["student"]["checkpoint_sha256"],
                    nedo_sha256=conf["methods"]["teacher10"]["checkpoint_sha256"],
                    robot_contact=published["robot_contact"])
    for k in ("checkpoint_sha256", "nedo_sha256", "gpu", "repeats"):
        if k in original:
            assert archived[k] == original[k]
    if not metadata.exists():
        for key, field in (("teacher10", "nedo_sha256"), ("student", "checkpoint_sha256")):
            assert original["methods"][key]["checkpoint_sha256"] == archived[field]
    path = source / "input.npz"
    if not path.exists():
        path = source / "rollout.npz"
    with np.load(path) as data:
        if published["robot_contact"]:
            sim, geo, meta = common_robot_setup(case)
            for key in ("body_positions", "body_faces", "body_parts", "body_face_offsets", "qpos",
                        "active_grasp", "time_s"):
                np.testing.assert_array_equal(geo[key], data[key])
            colliders = meta["robot_contact"]["colliders_sha256"]
            assert colliders == published["robot_contact"]["colliders_sha256"]
        else:
            geo = {k: data[k] for k in ("active_grasp", "time_s")}
            sim = IterativeCloth(data["rest"], data["faces"], data["targets"], data["masks"])
            colliders = None
    inputs = dict(mesh_sha256=digest(sim.rest, sim.faces), control_sha256=digest(sim.targets, sim.masks),
                  physics_steps=len(sim.controls), vertices=len(sim.rest))
    for key, value in inputs.items():
        if value != original[key] or value != published[key]:
            raise ValueError(f"Input mismatch: {key}")
    assert str(torch.__version__) == conf["pytorch"] and wp.__version__ == "1.18.0"
    assert torch.cuda.get_device_name() == archived["gpu"]
    assert archived["repeats"] == 3 and archived["warmup_steps"] == 90
    print("Verified all shared inputs", flush=True)
    if paired or suite or replay:
        solvers = compare(sim, geo, archived, inputs, case, out, replay)
        if paired:
            return
        for key in ("teacher10", "student"):
            scene, network, count = solvers[key]
            track = capture_rollout(scene, network, count, capture_update=True)
            audit(scene, geo, case, out, track, key, dict(**inputs, scene=case, solver=key))
        if replay:
            return
        sim = solvers["vbd"][0]
    else:
        attach_shared_vbd(sim)
        controls = sim.controls
        sim.controls = controls[:90]
        sim.run(None, SWEEPS, dat=True)
        sim.controls = controls
        print("Warm-up complete", flush=True)
    results = dict(**inputs, scene=case, gpu=archived["gpu"], warp=wp.__version__,
                   torch=str(torch.__version__), colliders_sha256=colliders,
                   warmup_steps=90, solver="Newton VBD with NeDO contact and DAT",
                   sweeps=SWEEPS, substeps=1, hz=300, runs=[])
    if suite:
        results["runs"] = json.loads((out / "paired.json").read_bytes())["timings"]["vbd"]
    else:
        for i in range(3):
            ms, _ = sim.run(None, SWEEPS, dat=True)
            assert len(ms) == len(controls) and np.isfinite(ms).all()
            save_array(out / f"timing-{i}.npy", ms)
            results["runs"].append(dict(p95_ms=float(np.quantile(ms, .95)), total_ms=float(ms.sum())))
            print("Timing", i + 1, results["runs"][-1], flush=True)
        results["p95_ms"] = float(np.median([row["p95_ms"] for row in results["runs"]]))
        (out / "timing.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    poses = capture_rollout(sim, None, SWEEPS, capture_update=False)
    audit(sim, geo, case, out, poses, "vbd", results)


def audit(sim, geo, case, out, poses, key, results):
    suffix = "" if key == "vbd" else "-" + key
    assert np.isfinite(poses).all() and len(poses) == len(sim.controls) + 1
    save_array(out / f"capture{suffix}.npy", poses)
    print("Saved capture", flush=True)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    own = audit_reference(poses, sim.rest, sim.faces, sim.edges)
    poses_bad = {"self": own["pose_intersections_frames"]}
    paths_bad = {"self": own["unsafe_committed_frame_segments"]}
    if "body_positions" in geo:
        for domain in (["robot", "worktop"] if case == "robot-tshirt-neck-lift" else ["robot"]):
            body = audit_robot_contact(poses, sim.faces, sim.edges, geo, sim.masks, worktop=domain == "worktop")
            poses_bad[domain] = body["penetrating_frames"]
            paths_bad[domain] = body["unsafe_frame_paths"]
    mask = geo["active_grasp"]
    if case == "robot-square":
        results["final_stack"] = stack_summary(poses[-1], sim.faces, False)
    results.update(positions_sha256=digest(poses),
                   peak_grasp_error_mm=float(1000 * np.linalg.norm((poses - sim.targets)[mask], axis=-1).max(initial=0)),
                   unsafe_poses=len(set().union(*poses_bad.values())),
                   unsafe_paths=len(set().union(*paths_bad.values())))
    for domain in poses_bad:
        results[domain + "_poses"] = len(poses_bad[domain])
        results[domain + "_paths"] = paths_bad[domain]
    (out / f"metrics{suffix}.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    print("Complete", case, key, results["unsafe_paths"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paired", action="store_true", help="Interleaved three-way timing only")
    parser.add_argument("--case", default="robot-square")
    mode.add_argument("--suite", action="store_true", help="Time all solvers and audit separate captures")
    mode.add_argument("--replay", action="store_true", help="Refresh ordinary NeDO and LiNE captures only")
    args = parser.parse_args()
    run(args.case, args.paired, args.suite, args.replay)

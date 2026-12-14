"""Join the three timing runs and the first independent capture for each method."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from run_nedo_robot_four_layer import probe_columns

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "docs/benchmarks/v0.19b-500"
RUN = ROOT / "outputs/line-v019b/test-500"
FOLD = RUN / "evaluation/robot-square"
VBD = RUN / "vbd-shared5/robot-square"
KEYS = ("student", "teacher10", "vbd")
NAMES = {"student": "LiNE", "teacher10": "NeDO", "vbd": "VBD"}
CONFIGS = {"student": "5", "teacher10": "10 + DAT", "vbd": "5 + DAT"}


def read(path):
    return json.loads(path.read_bytes())


def tracks():
    with np.load(FOLD / "rollout.npz") as data:
        geo = {k: data[k] for k in ("time_s", "faces", "qpos")}
        for key in KEYS[:2]:
            geo[key] = data[key + "_positions"]
            np.testing.assert_array_equal(geo[key], np.load(FOLD / f"capture-{key}-0.npy"))
    geo["vbd"] = np.load(VBD / "capture.npy")
    for key in KEYS:
        x = geo[key]
        assert x.shape == (len(geo["time_s"]), 1089, 3) and np.isfinite(x).all()
        np.testing.assert_array_equal(x[0], geo["student"][0])
    return geo


def runs_of_true(mask):
    """Zero-based half-open ranges over consecutive frame intervals."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def aggregate():
    source = read(RELEASE / "results.json")
    case = source["cases"]["robot-square"]
    paired = read(VBD / "paired.json")
    vbd = read(VBD / "metrics.json")
    audit = read(FOLD / "metrics.json")
    geo = tracks()
    for field in ("mesh_sha256", "control_sha256", "vertices", "physics_steps"):
        assert case[field] == paired[field] == vbd[field] == audit[field]
    assert paired["colliders_sha256"] == vbd["colliders_sha256"] == case["robot_contact"]["colliders_sha256"]
    for key, id_field in (("student", "checkpoint_sha256"), ("teacher10", "nedo_sha256")):
        assert source["setup"]["methods"][key]["checkpoint_sha256"] == paired[id_field] == audit[id_field]
    assert paired["gpu"] == vbd["gpu"] == source["setup"]["gpu"]
    assert paired["warp"] == vbd["warp"] and paired["torch"] == vbd["torch"]
    assert paired["hz"] == 300 and vbd["sweeps"] == 5 and vbd["substeps"] == 1
    assert len(paired["order"]) == 3 and all(set(col) == set(KEYS) for col in zip(*paired["order"]))
    steps = case["physics_steps"]
    timings = paired.pop("timings")
    result = dict(**paired, pose_source="first ordinary capture, separate from timing",
                  ipc_interval_index="zero-based, half-open ranges", methods={})
    for key in KEYS:
        ts = timings[key]
        assert len(ts) == 3
        for i, item in enumerate(ts):
            values = np.load(VBD / f"paired-{key}-{i}.npy")
            assert values.shape == (steps,) and np.isclose(np.quantile(values, .95), item["p95_ms"])
        if key == "vbd":
            self_ids, arm_ids = vbd["self_paths"], vbd["robot_paths"]
            stack = vbd["final_stack"]
            union_size = vbd["unsafe_paths"]
        else:
            m = audit["methods"][key]
            self_ids = m["ccd"]["unsafe_committed_frame_segments"]
            arm_ids = m["robot_contact_ccd"]["unsafe_frame_paths"]
            stack = case["methods"][key]["motion"]["final_stack"]
            union_size = case["methods"][key]["ipc_captures"]["ordinary_1"]["unsafe_paths"]
        masks = np.zeros((2, steps), bool)
        for row, ids in enumerate((self_ids, arm_ids)):
            assert all(1 <= i <= steps for i in ids)
            masks[row, np.asarray(ids, dtype=int) - 1] = True
        combined = masks.any(axis=0)
        assert combined.sum() == union_size
        points = stack["probe_corners_cloth_xz_m"]
        assert points == vbd["final_stack"]["probe_corners_cloth_xz_m"]
        layers = probe_columns(geo[key][-1], geo["faces"], *points)
        grid = np.array([len(x) for x in layers]).reshape(7, 7).T
        good = int((grid == 4).sum())
        assert good == stack["probes_with_expected_layers"]
        fingerprint = sha256(geo[key].tobytes()).hexdigest()
        if key == "vbd":
            assert fingerprint == vbd["positions_sha256"]
        result["methods"][key] = dict(label=NAMES[key], iterations=CONFIGS[key], timing_runs=ts,
            p95_ms=median(x["p95_ms"] for x in ts), positions_sha256=fingerprint,
            self_paths=int(masks[0].sum()), robot_paths=int(masks[1].sum()), unsafe_paths=union_size,
            unsafe_ranges=runs_of_true(combined), self_ranges=runs_of_true(masks[0]),
            robot_ranges=runs_of_true(masks[1]), four_layers=good, layer_map=grid.tolist())
    result["vbd_solver"] = vbd["solver"]
    result["probe_bounds_xz_m"] = points
    ms = result["methods"]
    result["line_p95_reduction_pct"] = {
        k: 100 * (1 - ms["student"]["p95_ms"] / ms[k]["p95_ms"]) for k in KEYS[1:]}
    return result


if __name__ == "__main__":
    results = aggregate()
    (RELEASE / "fold-comparison.json").write_text(
        json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
    for method, m in results["methods"].items():
        print(method, m["p95_ms"], m["four_layers"], m["unsafe_paths"])
    print(results["line_p95_reduction_pct"])

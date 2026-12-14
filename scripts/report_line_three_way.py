"""Verify the matched holdouts, then publish tables, ranges and independent IPC results."""
import argparse
import csv
from hashlib import sha256
import json
from statistics import median

import numpy as np

from line_visual_comparison import NAMES, RELEASE, RUN, read, runs_of_true, tracks
from report_line_v014c import CASES, NECK

ORDER = ("teacher10", "vbd", "student")
FOLD_CASE = "robot-square"
COLORS = dict(teacher10="#485773", vbd="#007b70", student="#006bc5")
OUT = RELEASE / "suite-comparison.json"


def load_tracks(name, case):
    path = RUN / case["gif"]
    folder = path.parent
    source = folder / "input.npz"
    with np.load(source if source.exists() else folder / "rollout.npz") as data:
        g = {k: data[k] for k in ("rest", "faces", "targets", "masks", "active_grasp", "time_s", "qpos")
             if k in data}
    if name == FOLD_CASE:
        g.update(tracks())
    else:
        for key in ORDER:
            fn = "capture.npy" if key == "vbd" else f"capture-{key}.npy"
            g[key] = np.load(RUN / "vbd-shared5" / name / fn)
    for key in ORDER:
        assert g[key].shape == (case["physics_steps"] + 1, case["vertices"], 3)
        assert np.isfinite(g[key]).all()
        np.testing.assert_array_equal(g[key][0], g["rest"])
    np.testing.assert_allclose(g["time_s"], np.arange(case["physics_steps"] + 1) / 300, atol=1e-6)
    for a, b, field in (("rest", "faces", "mesh_sha256"), ("targets", "masks", "control_sha256")):
        assert sha256(g[a].tobytes() + g[b].tobytes()).hexdigest() == case[field]
    return g


def replay_delta(case, key, g):
    """Compare two distinct ordinary captures under the same archived controls."""
    with np.load((RUN / case["gif"]).parent / "rollout.npz") as data:
        ordinary = "student_ordinary_positions" if key == "student" and "student_ordinary_positions" in data else key + "_positions"
        previous = data[ordinary]
    error = np.linalg.norm(g[key] - previous, axis=-1)
    return dict(archive_positions_sha256=sha256(previous.tobytes()).hexdigest(),
                archive_replay_free_rmse_mm=float(np.sqrt(np.square(error[~g["masks"]]).mean())) * 1000,
                archive_replay_peak_vertex_mm=float(error.max()) * 1000)


def settling(name, case, g):
    from benchmark_nedo_speed_jitter import PIN_MARGIN_S, stable_free_area, spatial_rms
    from analyze_nedo_jitter import high_pass
    from run_nedo_robot_four_layer import SCHEDULE

    src = read((RUN / case["gif"]).parent / "metrics.json")
    t = g["time_s"]
    if name in ("robot-dangle", FOLD_CASE):
        stop = case["lift"]["hold_start_s"] if case["lift"] else SCHEDULE.b_released
        start, end = stop + .05, float(t[-1] - .02)
    else:
        start, end = src["jitter"]["windows_s"]["settling"]
    window = (t >= start - 1e-9) & (t < end - 1e-9)
    hz = 1 / (t[1] - t[0])
    w = stable_free_area(g["rest"], g["faces"], g["masks"], round(PIN_MARGIN_S * hz))
    values = {}
    for key in ORDER:
        residual = high_pass(g[key].astype(np.float64) * 1000, hz, 20)
        rms = float(np.sqrt(np.mean(spatial_rms(residual, w)[window] ** 2)))
        if name == FOLD_CASE and key != "vbd":
            expected = src["jitter"]["methods"][key]["by_cutoff_hz"]["20"]["settling"]["rms_mm"]
            np.testing.assert_allclose(rms, expected)
        values[key] = rms * 1000
    return [start, end], values


def crossings(name, case, key, folder, fingerprint):
    if name == FOLD_CASE:
        fold = read(RELEASE / "fold-comparison.json")["methods"][key]
        assert fingerprint == fold["positions_sha256"]
        if key == "vbd":
            audit = read(folder / "metrics.json")
            assert audit["self_poses"] == 0
            total = audit["robot_poses"]
            poses = {k: audit[k + "_poses"] for k in ("self", "robot")}
        else:
            audit = case["methods"][key]["ipc_captures"]["ordinary_1"]
            total = audit["unsafe_poses"]
            poses = {k: v["poses"] for k, v in audit["domains"].items()}
        return dict(unsafe_poses=total, **{k + "_poses": n for k, n in poses.items()},
                    **{k: fold[k] for k in ("unsafe_paths", "unsafe_ranges", "self_paths", "robot_paths",
                                            "self_ranges", "robot_ranges", "four_layers")})
    audit = read(folder / ("metrics.json" if key == "vbd" else f"metrics-{key}.json"))
    assert audit["scene"] == name and audit["positions_sha256"] == fingerprint
    for k in ("mesh_sha256", "control_sha256", "physics_steps", "vertices"):
        assert audit[k] == case[k]
    domains = ["self"]
    if case["robot_contact"]:
        domains.append("robot")
    if name == NECK:
        domains.append("worktop")
    union = np.zeros(case["physics_steps"], dtype=bool)
    result = dict(unsafe_poses=audit["unsafe_poses"], unsafe_paths=audit["unsafe_paths"])
    for d in domains:
        ids = np.asarray(audit[d + "_paths"], dtype=int)
        assert np.all((ids > 0) & (ids <= len(union)))
        flag = np.zeros_like(union)
        flag[ids - 1] = True
        union |= flag
        result[d + "_ranges"] = runs_of_true(flag)
        result[d + "_paths"] = int(flag.sum())
        result[d + "_poses"] = audit[d + "_poses"]
    assert int(union.sum()) == result["unsafe_paths"]
    result["unsafe_ranges"] = runs_of_true(union)
    return result


def measure(name, source, reference):
    case = source["cases"][name]
    folder = RUN / "vbd-shared5" / name
    paired, vbd = read(folder / "paired.json"), read(folder / "metrics.json")
    for k in ("mesh_sha256", "control_sha256", "physics_steps", "vertices"):
        assert case[k] == paired[k] == vbd[k]
    assert paired["colliders_sha256"] == vbd["colliders_sha256"] == (case["robot_contact"] or {}).get("colliders_sha256")
    for k in ("gpu", "warp", "torch", "warmup_steps", "hz", "scene"):
        assert paired[k] == vbd[k]
    for k in ("gpu", "warp", "torch", "warmup_steps", "hz", "checkpoint_sha256", "nedo_sha256", "order"):
        assert paired[k] == reference[k]
    assert paired["order"] == [list(ORDER[i:] + ORDER[:i]) for i in range(3)]
    assert vbd["sweeps"] == 5 and vbd["substeps"] == 1 and vbd["solver"] == reference["vbd_solver"]
    assert paired["scene"] == name and paired["hz"] == 300 and paired["warmup_steps"] == 90
    g = load_tracks(name, case)
    window, jitter = settling(name, case, g)
    steps = case["physics_steps"]
    result = {k: paired[k] for k in ("vertices", "physics_steps", "mesh_sha256", "control_sha256", "colliders_sha256")}
    result.update(settling_window_s=window, methods={})
    free = ~g["masks"]
    raw = {}
    for key in ORDER:
        runs = paired["timings"][key]
        ms = np.stack([np.load(folder / f"paired-{key}-{i}.npy") for i in range(3)])
        assert ms.shape == (3, steps) and np.isfinite(ms).all() and (ms > 0).all()
        np.testing.assert_allclose(np.quantile(ms, .95, axis=1), [r["p95_ms"] for r in runs])
        np.testing.assert_allclose(ms.sum(axis=1), [r["total_ms"] for r in runs])
        if name == FOLD_CASE:
            assert runs == reference["methods"][key]["timing_runs"]
        raw[f"{name}.{key}"] = ms
        x = g[key]
        fingerprint = sha256(x.tobytes()).hexdigest()
        ipc = crossings(name, case, key, folder, fingerprint)
        if name != FOLD_CASE and key != "vbd":
            ipc.update(replay_delta(case, key, g))
        err = np.square(x - g["teacher10"]).sum(axis=-1)
        grip = np.linalg.norm((x - g["targets"])[g["active_grasp"]], axis=-1)
        result["methods"][key] = dict(
            label=NAMES[key], positions_sha256=fingerprint, timing_runs=runs,
            p95_ms=median(r["p95_ms"] for r in runs), total_s=median(r["total_ms"] for r in runs) / 1000,
            settling_rms_um=jitter[key], peak_grasp_error_mm=float(grip.max(initial=0)) * 1000,
            free_rmse_vs_nedo_mm=float(np.sqrt(err[free].mean())) * 1000,
            final_rmse_vs_nedo_mm=float(np.sqrt(err[-1, free[-1]].mean())) * 1000,
            safe_path_pct=100 * (1 - ipc["unsafe_paths"] / steps), **ipc)
    m = result["methods"]
    result["line_p95_reduction_pct"] = {k: 100 * (1 - m["student"]["p95_ms"] / m[k]["p95_ms"]) for k in ORDER[:2]}
    print(name, [(round(m[k]["p95_ms"], 2), m[k]["unsafe_paths"]) for k in ORDER], flush=True)
    return result, raw


def summarize(cases):
    summary = {}
    for k in ORDER:
        rows = [c["methods"][k] for c in cases.values()]
        stats = dict(median_scene_p95_ms=median(m["p95_ms"] for m in rows),
                     sum_median_total_s=sum(m["total_s"] for m in rows),
                     zero_path_scenes=sum(m["unsafe_paths"] == 0 for m in rows),
                     zero_pose_and_path_scenes=sum(not (m["unsafe_paths"] or m["unsafe_poses"]) for m in rows),
                     unsafe_paths=sum(m["unsafe_paths"] for m in rows),
                     unsafe_poses=sum(m["unsafe_poses"] for m in rows))
        for domain in ("self", "robot", "worktop"):
            stats[domain + "_paths"] = sum(m.get(domain + "_paths", 0) for m in rows)
        if k != "student":
            reductions = [c["line_p95_reduction_pct"][k] for c in cases.values()]
            stats.update(median_line_reduction_pct=median(reductions),
                         line_faster=sum(v > 0 for v in reductions),
                         line_reduces_at_least_20_pct=sum(v >= 20 - 1e-10 for v in reductions))
        summary[k] = stats
    return summary


def publish():
    source, reference = read(RELEASE / "results.json"), read(RELEASE / "fold-comparison.json")
    assert list(CASES) == source["scene_order"]
    setup = {k: reference[k] for k in ("gpu", "torch", "warp", "hz", "warmup_steps", "order", "ipc_interval_index")}
    setup.update(repeats=3, pose_source="One separate ordinary capture per method. Original matched fold retained.",
                 methods=source["setup"]["methods"] | {"vbd": dict(solver=reference["vbd_solver"], sweeps=5,
                                                                   substeps=1, dat=True)})
    for key, field in (("teacher10", "nedo_sha256"), ("student", "checkpoint_sha256")):
        assert setup["methods"][key]["checkpoint_sha256"] == reference[field]
    cases, raw = {}, {}
    for name in CASES:
        cases[name], series = measure(name, source, reference)
        raw.update(series)
    report = dict(setup=setup, scene_order=list(CASES), cases=cases, summary=summarize(cases),
                  total_paths=sum(c["physics_steps"] for c in cases.values()))
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    np.savez_compressed(RELEASE / "suite-timings-ms.npz", **raw)
    fields = ["scene", "vertices", "physics_steps", "solver", "p95_ms", "p95_min_ms", "p95_max_ms",
              "total_s", "unsafe_paths", "safe_path_pct", "self_paths", "robot_paths", "worktop_paths",
              "unsafe_poses", "self_poses", "robot_poses", "worktop_poses", "free_rmse_vs_nedo_mm",
              "final_rmse_vs_nedo_mm", "settling_rms_um", "peak_grasp_error_mm", "four_layers",
              "archive_replay_free_rmse_mm", "archive_replay_peak_vertex_mm"]
    with OUT.with_suffix(".csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for name, c in cases.items():
            for k in ORDER:
                row = c["methods"][k]
                values = [t["p95_ms"] for t in row["timing_runs"]]
                writer.writerow(dict(c, **row, scene=name, solver=NAMES[k],
                                     p95_min_ms=min(values), p95_max_ms=max(values)))
    print(report["summary"])


def plot(report, unsafe):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(10.6, 3.95), layout="constrained")
    names = report["scene_order"]
    assert names == list(CASES)
    x = np.arange(len(names))
    labels = ("NeDO 10 + DAT", "VBD 5 + DAT", "LiNE 5")
    for i, k in enumerate(ORDER):
        rows = [report["cases"][name]["methods"][k] for name in names]
        color = COLORS[k]
        style = dict(label=labels[i], color=color, marker=("s", "^", "o")[i], lw=2.05,
                     ls=("--", "-.", "-")[i], ms=(9, 7, 4.5)[i], mfc=color if i == 2 else "white",
                     markeredgewidth=1.6, zorder=4+i)
        if unsafe:
            ax.plot(x, [100 - m["safe_path_pct"] for m in rows], **style)
        else:
            y = np.array([m["p95_ms"] for m in rows])
            trials = np.array([[r["p95_ms"] for r in m["timing_runs"]] for m in rows])
            offset = x + (i-1) * .065
            ax.errorbar(offset, y, yerr=[y-trials.min(1), trials.max(1)-y], ls="none",
                        lw=1.3, capsize=3, color=color, alpha=.65)
            ax.plot(offset, y, **style)
    ax.set_xticks(x, [CASES[n] for n in names])
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.8, color="#dbe2e8")
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(colors="#263748")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#8591a0")
    ax.margins(x=.04)
    if unsafe:
        ax.set(ylim=(-6, 106), ylabel="Unsafe intervals")
        ax.yaxis.set_major_formatter(PercentFormatter(100))
    else:
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Step p95 (ms)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), frameon=False, ncols=3, borderaxespad=0)
    ax.text(1, 1.055, "One replay per solver" if unsafe else "Median and range of 3 runs",
            ha="right", transform=ax.transAxes, color="#475e72")
    name = "unsafe" if unsafe else "p95"
    fig.savefig(RELEASE / f"suite-{name}.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Draw figures from the published JSON")
    if parser.parse_args().plot_only:
        for unsafe in (False, True):
            plot(read(OUT), unsafe)
    else:
        publish()

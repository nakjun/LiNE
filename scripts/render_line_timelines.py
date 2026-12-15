"""Render the v0.19B README animations from the verified 300 Hz captures.

The moving views use one time index for all solvers. Six fixed columns show
the same 0/20/40/60/80/100 percent samples as the manuscript figures.
"""

import argparse
import subprocess
from hashlib import sha256

import numpy as np
import pyvista as pv
from line_visual_comparison import RELEASE, read
from PIL import Image, ImageDraw, ImageFont
from render_line_fold_comparison import (
    ROBOTS,
    RobotGeometry,
    camera,
    load_mujoco,
    to_world,
)
from render_line_visual_abstract import WORK, register_fonts
from report_line_three_way import FOLD_CASE, OUT, load_tracks

SOLVERS = ("vbd", "teacher10", "student")
LABELS = ("VBD", "NeDO", "LiNE (ours)")
COLORS = ("#00796e", "#455b74", "#1255d2")
SCENES = {
    "robot-square": "Two successive folds",
    "robot-tshirt-neck-lift": "Neckline pull",
    "robot-dangle": "Single-point hold",
    "robot-skirt": "Skirt lift",
    "diagonal_slide": "Diagonal slide",
    "delayed_twist": "Delayed twist",
    "reopen_refold": "Reopen and refold",
    "diffcloth-flag-cross": "Cross-axis fold",
    "diffcloth-flag-offset": "Offset fold",
}
FABRIC = {"robot-dangle": "#00ae98", "robot-skirt": "#f22b78", "robot-tshirt-neck-lift": "#ff9b07"}
INK, GRAY, LINE, BLUE, RED = "#102445", "#4b617e", "#d6e2f1", "#1255d2", "#cf3f3f"
W, H, FPS = 1440, 850, 15
LIVE, STRIP, GAP, THUMB = 194, 476, 158, 150
VW, VH = 252, 204
DEST = RELEASE / "timelines"
WORKDIR = WORK / "timelines"


def schedule(total):
    keys = np.rint(np.linspace(0, total, 6)).astype(int)
    # Include every snapshot exactly in playback, even for non-divisible durations.
    n = max(1, round(total / 300 * FPS / 5))
    frames = np.rint(np.interp(np.arange(5 * n + 1), np.arange(6) * n, keys)).astype(int)
    assert np.array_equal(frames[::n], keys)
    return keys, frames


def counts_for(row, steps):
    flags = np.zeros(steps + 1, dtype=int)
    for a, b in row["unsafe_ranges"]:
        assert 0 <= a < b <= steps
        flags[a + 1 : b + 1] = 1
    counts = flags.cumsum()
    assert counts[-1] == row["unsafe_paths"]
    return counts


def views(name, d, frames):
    fixture, robot = {}, None
    if name in ROBOTS:
        mj = load_mujoco()
        base = ROBOTS[name]
        fixture = read(base / "robot_metrics.json")
        robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(base / "workcell.xml")))
    eye, target, _ = camera(name, d)
    if name == FOLD_CASE:
        eye, target = (-1.76, -0.37, 2.89), (-0.04, 0.16, 1.005)
    # Fit a single orthographic camera to all vertices and robot poses shown.
    axis = np.subtract(eye, target)
    axis /= np.linalg.norm(axis)
    right = np.cross([0, 0, 1], axis)
    right /= np.linalg.norm(right)
    basis = np.stack((right, np.cross(axis, right), axis)).T
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for t in frames:
        clouds = [to_world(d[k][t]) for k in SOLVERS]
        if robot:
            clouds.append(robot.points(d["qpos"][t]))
        for cloud in clouds:
            coords = cloud @ basis
            lo, hi = np.minimum(lo, coords.min(0)), np.maximum(hi, coords.max(0))
    target = basis @ ((lo + hi) / 2)
    scale = 0.545 * max(hi[1] - lo[1], (hi[0] - lo[0]) * VH / VW)
    faces = np.column_stack((np.full(len(d["faces"]), 3), d["faces"])).ravel()
    plot = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(VW * 6, VH * 2), border=False)
    plot.ren_win.SetMultiSamples(4)
    surfaces, arms = {}, {}
    try:
        for i, key in enumerate(SOLVERS):
            plot.subplot(0, i)
            plot.set_background("#f1f5fa")
            if fixture and fixture.get("visible_worktable", True):
                z = fixture["support_height_m"]
                box = pv.Box(bounds=(*fixture["support_x_m"], *fixture["support_y_m"], z - 0.03, z))
                plot.add_mesh(box, color="#c7d2dd", ambient=0.50, diffuse=0.50)
            if robot:
                arm = pv.PolyData(robot.points(d["qpos"][0]), robot.faces)
                arm.cell_data["rgb"] = robot.rgb
                plot.add_mesh(
                    arm,
                    scalars="rgb",
                    rgb=True,
                    smooth_shading=True,
                    ambient=0.3,
                    diffuse=0.7,
                    specular=0.24,
                    specular_power=24,
                )
                arms[key] = arm
            mesh = pv.PolyData(to_world(d[key][0]), faces)
            mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            actor = plot.add_mesh(
                mesh,
                color=FABRIC.get(name, "#1275ff"),
                show_edges=False,
                ambient=0.55,
                diffuse=0.61,
                specular=0.12,
                specular_power=24,
            )
            actor.prop.interpolation = "phong"
            surfaces[key] = mesh
            plot.enable_parallel_projection()
            plot.camera_position = [target + 4 * axis, target, (0, 0, 1)]
            plot.camera.parallel_scale = scale
        for t in frames:
            xyz = robot.points(d["qpos"][t]) if robot else None
            for key in SOLVERS:
                if robot:
                    arms[key].points = xyz
                    if "Normals" in arms[key].point_data:
                        del arms[key].point_data["Normals"]
                    arms[key].compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
                surfaces[key].points = to_world(d[key][t])
                # VTK can keep the previous normals when only the vertices change.
                del surfaces[key].point_data["Normals"]
                surfaces[key].compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            plot.render()
            pixels = plot.screenshot()
            yield (
                t,
                [
                    Image.fromarray(pixels[:, i * VW * 2 : (i + 1) * VW * 2]).resize(
                        (VW, VH), Image.Resampling.LANCZOS
                    )
                    for i in range(3)
                ],
            )
    finally:
        plot.close()


def compose(name, row, captured, keys, frames):
    total = row["physics_steps"]
    methods = row["methods"]
    counts = [counts_for(methods[k], total) for k in SOLVERS]
    fonts = {}

    def text(x, y, value, size, color=INK, weight="Text", anchor="lm"):
        if (weight, size) not in fonts:
            fonts[weight, size] = ImageFont.truetype(str(WORK / (weight + ".ttf")), size)
        draw.text((x, y), value, fill=color, font=fonts[weight, size], anchor=anchor)

    template = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(template)
    text(22, 37, "LiNE", 43, BLUE, "Black")
    draw.line((144, 16, 144, 56), LINE, 2)
    text(167, 37, SCENES[name], 34, INK, "Bold")
    text(1416, 37, f"{row['vertices']:,} vertices    /    300 Hz    /    {total:,} steps", 23, GRAY, "Bold", "rm")
    draw.line((22, 72, W - 22, 72), LINE, 2)
    text(22, 110, "Solver", 22, GRAY, "Bold")
    for j, t in enumerate(keys):
        text(STRIP + j * GAP + THUMB // 2, 110, f"Step {t:,}", 21, GRAY, "Bold", "mm")
    for i, k in enumerate(SOLVERS):
        m = methods[k]
        y = 144 + 222 * i
        text(22, y + 23, LABELS[i], 28, COLORS[i], "Black")
        draw.line((22, y + 50, 169, y + 50), COLORS[i], 4)
        text(22, y + 78, "Step p95", 19, GRAY)
        text(22, y + 108, f"{m['p95_ms']:.2f} ms", 25, INK, "Bold")
        text(22, y + 152, "Unsafe intervals", 18, GRAY)
        for j, t in enumerate(keys):
            tile = captured[t][i].resize((THUMB, round(VH * THUMB / VW)), Image.Resampling.LANCZOS)
            template.paste(tile, (STRIP + j * GAP, y + 3))
        text(STRIP, y + 180, "0.00 s", 18, GRAY)
        text(STRIP + GAP * 5 + THUMB, y + 180, f"{total / 300:.2f} s", 18, GRAY, "Text", "rm")
        if name == FOLD_CASE:
            text(
                STRIP + 470,
                y + 180,
                f"Final four-layer sites   {m['four_layers']} / 49",
                19,
                COLORS[i],
                "Bold",
                "mm",
            )
        draw.line((22, y + 212, W - 22, y + 212), LINE, 1)
    draw.rectangle((23, 822, 49, 831), RED)
    text(60, 826, "Intersection detected", 18, GRAY)
    text(
        1416,
        826,
        "Six fixed snapshots   /   Same camera and simulation time across solvers",
        19,
        GRAY,
        "Text",
        "rm",
    )
    for frame in frames:
        page = template.copy()
        draw = ImageDraw.Draw(page)
        text(LIVE + VW // 2, 110, f"Step {frame:,}   /   {frame / 300:.2f} s", 22, BLUE, "Bold", "mm")
        j = int(np.argmin(abs(keys - frame)))
        x = STRIP + j * GAP
        draw.rounded_rectangle((x, 88, x + THUMB - 1, 130), 7, fill=BLUE)
        text(x + THUMB // 2, 110, f"Step {keys[j]:,}", 21, "white", "Bold", "mm")
        for i, k in enumerate(SOLVERS):
            y = 144 + 222 * i
            page.paste(captured[frame][i], (LIVE, y))
            n = counts[i][frame]
            text(22, y + 182, (f"{n:,} / {frame:,}" if frame else "0"), 21, RED if n else INK, "Bold")
            draw.rectangle((x - 2, y, x + THUMB + 1, y + 127), outline=BLUE, width=3)
            # Align t=0 and t=end exactly under the respective column centers.
            x0, width = STRIP + THUMB // 2, GAP * 5
            bar_y = y + 146
            draw.line((x0, bar_y, x0 + width, bar_y), LINE, 9)
            mark = x0 + round(width * frame / total)
            if frame:
                draw.line((x0, bar_y, mark, bar_y), "#819bbd", 9)
            for a, b in methods[k]["unsafe_ranges"]:
                if a >= frame:
                    break
                left = x0 + int(width * a / total)
                right = x0 + int(width * min(frame, b) / total)
                draw.rectangle((left, bar_y - 5, right, bar_y + 4), RED)
            draw.line((mark, bar_y - 11, mark, bar_y + 11), INK, 4)
        yield page


def make(name, suite):
    row = suite["cases"][name]
    total = row["physics_steps"]
    keys, frames = schedule(total)
    d = load_tracks(name, read(RELEASE / "results.json")["cases"][name])
    for k in SOLVERS:
        assert sha256(d[k].tobytes()).hexdigest() == row["methods"][k]["positions_sha256"]
    captured = dict(views(name, d, frames))
    target = DEST / f"{name}.gif"
    temp = WORKDIR / f"{name}.tmp.gif"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-filter_complex",
        "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
        "-loop",
        "0",
        "-final_delay",
        "160",
        str(temp),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for image in compose(name, row, captured, keys, frames):
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"Could not encode {name}")
    with Image.open(temp) as gif:
        assert gif.size == (W, H) and gif.info["loop"] == 0 and gif.n_frames == len(frames)
        gif.seek(len(frames) // 2)
        gif.convert("RGB").save(WORKDIR / f"{name}.png")
    temp.replace(target)
    print(name, len(frames), "frames", target.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*")
    args = parser.parse_args()
    suite = read(OUT)
    assert set(suite["scene_order"]) == set(SCENES) and suite["setup"]["hz"] == 300
    for path in (DEST, WORKDIR):
        path.mkdir(exist_ok=True, parents=True)
    register_fonts()
    for scene in args.scenes or SCENES:
        make(scene, suite)

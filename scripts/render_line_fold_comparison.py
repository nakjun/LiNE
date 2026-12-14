"""Synchronized three-solver replays with one shared camera and time axis per holdout."""
import argparse
from hashlib import sha256
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from line_visual_comparison import KEYS, RELEASE, ROOT, read, tracks
from report_line_three_way import CASES, COLORS, FOLD_CASE, NECK, OUT, load_tracks
from run_nedo_robot_dangle import SCENE as DANGLE
from run_nedo_robot_skirt import SCENE as SKIRT
from run_nedo_robot_tshirt_lift import SCENE as SHIRT
from render_nedo_robot_demo import RobotGeometry, font, load_mujoco, to_world
from run_nedo_robot_four_layer import OUTPUT as SQUARE

W, H, VIEW, FPS = 1350, 640, 364, 15
ROBOTS = {NECK: SHIRT, "robot-dangle": DANGLE, "robot-skirt": SKIRT, FOLD_CASE: SQUARE}
CAMERAS = {
    FOLD_CASE: ((-1.90, -.46, 2.34), (-.06, 0., .96), .72),
    NECK: ((1.08, -1.20, 1.61), (-.25, 0., .83), .72),
    "robot-dangle": ((1.50, -1.14, 1.47), (-.10, .20, .88), .71),
    "robot-skirt": ((2.30, -.38, 1.50), (0., 0., .77), .79),
}
INK, GRAY, BG, RED = "#10253c", "#475e72", "#edf3f7", "#bd4433"


def camera(name, data):
    if name in CAMERAS:
        return CAMERAS[name]
    # Project all three trajectories onto the same camera plane, including the final pose.
    axis = np.array([1.3, -.65, 1.7])
    axis /= np.linalg.norm(axis)
    right = np.cross([0, 0, 1], axis)
    right /= np.linalg.norm(right)
    basis = np.stack((right, np.cross(axis, right), axis)).T
    xyz = np.vstack([to_world(data[k]).reshape(-1, 3) for k in KEYS]) @ basis
    target = basis @ ((xyz.max(0) + xyz.min(0)) / 2)
    scale = .56 * max(np.ptp(xyz[:, 1]), np.ptp(xyz[:, 0]) * VIEW / (W / 3))
    return target + 4 * axis, target, scale


def make_replay(name):
    if name == FOLD_CASE:
        data = tracks()
        report = read(RELEASE / "fold-comparison.json")
    else:
        report = read(OUT)["cases"][name]
        data = load_tracks(name, read(RELEASE / "results.json")["cases"][name])
    steps = report["physics_steps"]
    methods = report["methods"]
    frames = np.rint(np.linspace(0, steps, round(FPS * data["time_s"][-1]) + 1)).astype(int)
    robot, fixture = None, {}
    eye, target, scale = camera(name, data)
    if name in ROBOTS:
        mj = load_mujoco()
        scene = ROBOTS[name]
        robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(scene / "workcell.xml")))
        fixture = read(scene / "robot_metrics.json")
    plot = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(W, VIEW), border=False)
    plot.ren_win.SetMultiSamples(4)
    faces = np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel()
    arms, surfaces, counts = {}, {}, {}
    for i, key in enumerate(KEYS):
        assert sha256(data[key].tobytes()).hexdigest() == methods[key]["positions_sha256"]
        plot.subplot(0, i)
        plot.set_background(BG)
        if fixture and fixture.get("visible_worktable", True):
            z = fixture["support_height_m"]
            table = pv.Box(bounds=(*fixture["support_x_m"], *fixture["support_y_m"], z-.03, z))
            plot.add_mesh(table, color="#c2ced8", ambient=.50, diffuse=.5)
        if robot:
            arm = pv.PolyData(robot.points(data["qpos"][0]), robot.faces)
            arm.cell_data["paint"] = robot.rgb
            plot.add_mesh(arm, scalars="paint", rgb=True, smooth_shading=True, ambient=.28,
                          diffuse=.72, specular=.24, specular_power=24)
            arms[key] = arm
        surface = pv.PolyData(to_world(data[key][0]), faces)
        surface.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        actor = plot.add_mesh(surface, color="#0689f6", show_edges=False, ambient=.26,
                              diffuse=.83, specular=.12, specular_power=24)
        actor.prop.interpolation = "phong"
        surfaces[key] = surface
        plot.enable_parallel_projection()
        plot.camera_position = [eye, target, (0, 0, 1)]
        plot.camera.parallel_scale = scale
        flags = np.zeros(steps+1, dtype=int)
        for a, b in methods[key]["unsafe_ranges"]:
            flags[a+1:b+1] = 1
        counts[key] = np.cumsum(flags)
        assert counts[key][-1] == methods[key]["unsafe_paths"]

    output = ROOT / "docs/assets/line-v019b-fold-comparison.gif"
    if name != FOLD_CASE:
        output = RELEASE / "three-way" / (name + ".gif")
        output.parent.mkdir(parents=True, exist_ok=True)
    title_text = "Bimanual fold" if name == FOLD_CASE else CASES[name].replace("\n", " ")
    motion = "Same robot motion" if robot else "Same grips"
    subtitle = f"{report['vertices']:,} vertices    /    300 Hz    /    {motion}"
    duration = data["time_s"][-1]
    warning = "Red marks intervals with cloth self-intersection"
    if robot:
        warning += " or robot contact penetration" if name != NECK else ", robot penetration or table penetration"
    temp = output.with_suffix(".tmp.gif")
    filters = "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{W}x{H}", "-framerate", str(FPS),
               "-i", "-", "-filter_complex", filters, "-loop", "0", str(temp)]
    title, strong, body, small = font(29, bold=True), font(22, bold=True), font(20), font(18)
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in frames:
                xyz = robot.points(data["qpos"][frame]) if robot else None
                for key in KEYS:
                    if robot:
                        arms[key].points = xyz
                    surfaces[key].points = to_world(data[key][frame])
                    surfaces[key].compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
                plot.render()
                page = Image.new("RGB", (W, H), "white")
                page.paste(Image.fromarray(plot.screenshot()), (0, 126))
                draw = ImageDraw.Draw(page)
                draw.text((26, 15), title_text, font=title, fill=INK)
                draw.text((315, 24), subtitle, font=body, fill=GRAY)
                draw.text((W-27, 21), f"Simulation   {data['time_s'][frame]:.2f} / {duration:.2f} s", font=strong,
                          anchor="ra", fill=INK)
                for i, key in enumerate(KEYS):
                    row = methods[key]
                    x, end = i*W//3+24, (i+1)*W//3-24
                    color = COLORS[key]
                    draw.line((x, 68, end, 68), fill=color, width=4)
                    draw.text((x, 80), row["label"], font=title, fill=color)
                    note = "5 GNN calls" if key == "student" else ("5 sweeps + DAT" if key == "vbd" else "10 GNN calls + DAT")
                    draw.text((end, 88), note, font=body, fill=GRAY, anchor="ra")
                    if i:
                        draw.line((x-24, 126, x-24, H-20), fill="#cdd9e2", width=2)
                    draw.text((x, 501), f"Step p95    {row['p95_ms']:.2f} ms", font=strong, fill=color)
                    if frame == steps and name == FOLD_CASE:
                        draw.text((end, 505), f"4 layers   {row['four_layers']}/49", font=small, fill=INK, anchor="ra")
                    draw.text((x, 540), "Unsafe intervals", font=body, fill=INK)
                    draw.text((end, 540), f"{counts[key][frame]:,} / {frame:,}" if frame else "0",
                              font=strong, anchor="ra", fill=RED if counts[key][frame] else INK)
                    draw.rectangle((x, 580, end, 591), fill="#e6edf2")
                    for a, b in row["unsafe_ranges"]:
                        if a >= frame:
                            break
                        draw.rectangle((x+(end-x)*a/steps, 580, x+(end-x)*min(frame,b)/steps, 591), fill=RED)
                    mark = x+(end-x)*frame/steps
                    draw.line((mark, 575, mark, 596), fill=INK, width=3)
                draw.text((W//2, 605), warning + ".",
                          font=small, fill=GRAY, anchor="ma")
                rgb = page.tobytes()
                encoder.stdin.write(rgb)
            for _ in range(FPS * 2):
                encoder.stdin.write(rgb)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("GIF encoding failed")
    finally:
        plot.close()
    temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*")
    for scene in parser.parse_args().scenes or [FOLD_CASE]:
        make_replay(scene)
        print("Rendered", scene, flush=True)

"""Compose a compact visual abstract from the audited square fold and nine-scene report."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pymupdf
import pyvista as pv
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas
from scipy.ndimage import gaussian_filter

from line_visual_comparison import FOLD, NAMES
from render_line_visual_abstract import ASSETS, TITLE, WORK, register_fonts
from report_line_three_way import ORDER, OUT, read, summarize

W, H = 1600, 865
INK, SLATE, BLUE = "#102445", "#506480", "#1357d2"
TEAL, ORANGE, RULE = "#007d72", "#e25721", "#d6e0ec"
TIMES = (1.20, 4.20, 6.)
PIXELS = (1600, 1240)


def simulation(suite):
    row = suite["cases"]["robot-square"]
    with np.load(FOLD / "input.npz") as archive:
        data = {k: archive[k] for k in ("rest", "faces", "time_s", "active_grasp", "grip_ids", "masks", "targets")}
    data["xyz"] = np.load(FOLD / "capture-student-0.npy")
    fingerprint = sha256(data["xyz"].tobytes()).hexdigest()
    assert fingerprint == row["methods"]["student"]["positions_sha256"]
    for a, b, field in (("rest", "faces", "mesh_sha256"), ("targets", "masks", "control_sha256")):
        assert sha256(data[a].tobytes() + data[b].tobytes()).hexdigest() == row[field]
    return data


def world(points):
    return points[..., [0, 2, 1]] * [1., -1., 1.]


def footprint(plot, cloth):
    """A reference plane with soft contact shadows, without adding geometry to the solver."""
    grid = np.linspace(-.3, .3, 241)
    x, y = np.meshgrid(grid, grid)
    floor = pv.StructuredGrid(x, y, np.full_like(x, -.014))
    weights = np.exp(-np.maximum(cloth[:, 2], 0) / .065)
    indices = np.clip(np.rint((cloth[:, :2] + .30) * 400).astype(int), 0, len(grid)-1)
    stamp = np.zeros_like(x)
    np.add.at(stamp, (indices[:, 1], indices[:, 0]), weights)
    shade = np.clip(gaussian_filter(stamp, 8) * 8 + gaussian_filter(stamp, 3) * 5, 0, .55)
    rgb = np.array([234, 241, 251]) - shade.ravel(order="F")[:, None] * [155, 135, 91]
    floor.point_data["shadow"] = rgb.astype(np.uint8)
    plot.add_mesh(floor, scalars="shadow", rgb=True, lighting=False)
    corners = np.array([[-.30, -.30, -.013], [.30, -.30, -.013], [.30, .30, -.013], [-.30, .30, -.013]])
    plot.add_mesh(pv.lines_from_points(corners, close=True).tube(radius=.0014), color="#b7cbe5", lighting=False)
    for k in range(2):
        for i in range(20):
            a = np.array([-.298 + .030*i, 0., -.012])
            b = a + [.016, 0, 0]
            plot.add_mesh(pv.Line(np.roll(a[:2], k).tolist() + [a[2]], np.roll(b[:2], k).tolist() + [b[2]]).tube(radius=.0014),
                          color="#8aa7cf", lighting=False)


def gripper(plot, pt, right):
    """Schematic end effector anchored to the held vertex, not the MuJoCo collider."""
    vertical = np.array([0., 0., 1.])
    forward = np.cross(vertical, right)
    basis = np.stack([right, forward, vertical])
    def part(cx, z, width, depth, height, color):
        block = pv.Box(bounds=(-width/2, width/2, -depth/2, depth/2, -height/2, height/2))
        block.points = (block.points + [cx, 0., z]) @ basis + pt
        plot.add_mesh(block, color=color, ambient=.39, diffuse=.62, specular=.12)
    for sign in (-1, 1):
        part(sign*.032, .054, .020, .038, .065, "#506684")
        part(sign*.020, .021, .024, .033, .031, "#263856")
        part(sign*.036, .084, .040, .051, .022, "#cbd9e9")
    part(0, .117, .157, .073, .054, "#e7effc")
    part(0, .091, .138, .064, .013, "#253853")
    part(0, .113, .038, .075, .015, BLUE)
    for z, rad, height, color in ((.15, .046, .018, "#344966"), (.176, .038, .035, "#99aecb")):
        plot.add_mesh(pv.Cylinder(center=pt+vertical*z, direction=vertical, radius=rad, height=height),
                      color=color, smooth_shading=True, ambient=.35)


def render(data, j, direction, tilt, scale, focus):
    ix = np.abs(data["time_s"] - TIMES[j]).argmin()
    assert np.isclose(data["time_s"][ix], TIMES[j])
    xyz = world(data["xyz"][ix])
    mesh = pv.PolyData(xyz, np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel())
    mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
    phi, theta = np.radians([direction, tilt])
    axis = np.array([np.sin(phi)*np.cos(theta), -np.cos(phi)*np.cos(theta), np.sin(theta)])
    right = np.array([np.cos(phi), np.sin(phi), 0.])
    up = np.cross(axis, right)
    center = np.array([0., 0., focus])
    plot = pv.Plotter(off_screen=True, window_size=PIXELS)
    plot.set_background("white")
    plot.ren_win.SetMultiSamples(8)
    footprint(plot, xyz)
    actor = plot.add_mesh(mesh, color="#0b71ff", show_edges=False, ambient=.30, diffuse=.81,
                          specular=.17, specular_power=24)
    actor.prop.interpolation = "phong"
    if j < 2:
        grip_id = data["grip_ids"][j]
        assert data["active_grasp"][ix, grip_id]
        gripper(plot, xyz[grip_id], right)
    plot.camera_position = (center + 4*axis, center, up)
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = scale
    plot.screenshot(WORK / f"teaser-{j}.png")
    plot.close()
    if j == 2:
        return None
    # Use the exact projection matrix of the orthographic camera for the vector annotation.
    active = np.flatnonzero(data["active_grasp"][:, grip_id])
    trajectory = world(data["xyz"][active, grip_id])
    coords = (trajectory - center) @ np.stack((right, -up)).T
    return coords/(2*scale) * PIXELS[1] + np.array(PIXELS)/2, int(np.flatnonzero(active == ix)[0])


def prepare(suite):
    WORK.mkdir(parents=True, exist_ok=True)
    data = simulation(suite)
    for j in range(3):
        track = render(data, j, 135, 32, .395, .130)
        if track is not None:
            coords, cursor = track
            np.savez(WORK / f"teaser-{j}.npz", coords=coords, cursor=cursor)



def compose(suite, fold, korean=False, paper=False):
    def loc(en, ko):
        return ko if korean else en

    stats = suite["summary"]
    name = "line-v019b-teaser" + ("-figure1" if paper else "-ko" if korean else "")
    path = ASSETS / (name + ".pdf")
    scale = 178 / 25.4 * 72 / W
    c = Canvas(str(path), pagesize=(W*scale, H*scale), invariant=1, pageCompression=1)
    c.setAuthor("Sim2PhysicalAI")
    c.setTitle(TITLE)
    c.scale(scale, scale)
    c.setFillColor(HexColor("#ffffff"))
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setLineCap(1)
    c.setLineJoin(1)

    def text(x, y, words, size=26, color=INK, face="Bold", anchor="left", limit=None):
        if limit is not None:
            size = min(size, size*limit/pdfmetrics.stringWidth(words, face, size))
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[anchor](x, H-y, words)

    def stroke(points, color, width=2, dash=None):
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        c.setDash(dash or [])
        p = c.beginPath()
        p.moveTo(points[0][0], H-points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, H-y)
        c.drawPath(p)
        c.setDash([])

    def dot(x, y, r, fill):
        c.setFillColor(HexColor(fill))
        c.circle(x, H-y, r, fill=1, stroke=0)

    def arrow(x, y):
        stroke([(x-27, y), (x+25, y)], "#95acca", 5)
        stroke([(x+10, y-14), (x+25, y), (x+10, y+14)], "#95acca", 5)

    def graph(x, y):
        nodes = [(-27, 12), (-13, -24), (24, -17), (29, 20), (-1, 28), (4, 1)]
        for i in range(5):
            for j in ((i+1) % 5, 5):
                stroke([(x+nodes[k][0], y+nodes[k][1]) for k in (i, j)], "#82a2d9", 3)
        for i, (dx, dy) in enumerate(nodes):
            dot(x+dx, y+dy, 7 if i == 5 else 6, BLUE if i == 5 else INK)

    # Keep the inference schematic separate from the physical time axis.
    text(39, 100, "LiNE", 99, BLUE, "Black")
    if not paper:
        text(309, 60, "A Lightweight Neural Optimizer for", 36, limit=825)
        text(309, 104, "Cloth Simulation in Robotic Manipulation", 36, limit=825)
    else:
        text(309, 60, "Robotic cloth manipulation", 37)
        text(309, 103, "Two successive folds on a 1,089-vertex sheet", 30, SLATE, "Text")
    stroke([(1190, 29), (1190, 112)], RULE, 2)
    graph(1255, 71)
    text(1324, 68, "GNN × 5", 42, INK, "Black")
    text(1325, 104, loc("per physics step", "물리 스텝마다"), 25, SLATE, "Text")
    stroke([(40, 143), (1560, 143)], RULE)

    centers = [272, 800, 1328]
    width = 524
    top = 155
    height = width * PIXELS[1] / PIXELS[0]
    for j, x in enumerate(centers):
        left = x - width/2
        c.drawImage(str(WORK / f"teaser-{j}.png"), left, H-top-height, width, height)
        if j < 2:
            with np.load(WORK / f"teaser-{j}.npz") as path_data:
                xy = path_data["coords"] * width / PIXELS[0] + [left, top]
                cursor = int(path_data["cursor"])
            for color, weight in (("#ffffff", 8), (ORANGE, 4.5)):
                stroke(xy[:cursor+1], color, weight)
                stroke(xy[cursor:], color, weight, [7, 10])
            for point, radius in ((xy[0], 5), (xy[-1], 5), (xy[cursor], 10)):
                dot(*point, radius+3, "#ffffff")
                dot(*point, radius, ORANGE)
        else:
            # The local layer counts are measured on the original probe grid.
            layer_map = fold["layer_map"]
            assert np.sum(np.array(layer_map) == 4) == fold["four_layers"]
            for (row, col), layers in np.ndenumerate(layer_map):
                dot(1429+col*13, 198+row*13, 5.2, BLUE if layers == 4 else ORANGE)
            stroke([(1468, 291), (1468, 323), (1434, 387)], SLATE, 2.2)
            dot(1434, 387, 5, "#ffffff")
            text(1395, 236, f"{fold['four_layers']}/49", 49, INK, "Black", "right")
            text(1395, 271, loc("Four-layer sites", "4겹 지점"), 25, SLATE, "Bold", "right")
        stage = loc(("First fold", "Second fold", "Final shape")[j], ("첫 번째 접기", "두 번째 접기", "최종 형상")[j])
        sec = f"{TIMES[j]:.1f} s"
        split = x + (pdfmetrics.stringWidth(stage, "Bold", 31) - pdfmetrics.stringWidth(sec, "Text", 28))/2
        text(split-10, 585, stage, 31, INK, "Bold", "right")
        text(split+10, 585, sec, 28, SLATE, "Text")
    for x in (536, 1064):
        arrow(x, 365)

    stroke([(40, 629), (1560, 629)], INK, 2.4)
    stroke([(936, 669), (936, 829)], RULE, 2)
    text(42, 689, loc("Median step p95 reduction across 9 scenes",
                      "9개 장면의 스텝 p95 단축률 중앙값"), 31)
    for i, key in enumerate(ORDER[:2]):
        x = 42 + i*440
        value = stats[key]["median_line_reduction_pct"]
        text(x, 795, f"{value:.1f}%", 84, (BLUE, TEAL)[i], "Black")
        text(x+294, 753, "LiNE vs.", 24, SLATE, "Text")
        text(x+294, 795, NAMES[key], 35, INK, "Black")

    text(991, 689, loc("Scenes without crossings", "자세·경로 교차가 없는 장면"), 31)
    for i, k in enumerate(ORDER):
        y = 732 + 44*i
        text(993, y+8, NAMES[k], 26, BLUE if k == "student" else INK, "Bold")
        passed = []
        for name_key in suite["scene_order"]:
            row = suite["cases"][name_key]["methods"][k]
            passed.append(row["unsafe_paths"] == 0 and row["unsafe_poses"] == 0)
        assert sum(passed) == stats[k]["zero_pose_and_path_scenes"]
        for j, ok in enumerate(passed):
            dot(1135+j*39, y, 11.4, (SLATE, TEAL, BLUE)[i] if ok else "#e1e7ef")
        text(1555, y+9, f"{sum(passed)}/{len(passed)}", 28, INK, "Bold", "right")
    c.save()
    with pymupdf.open(path) as pdf:
        page = pdf[0]
        zoom = W/page.rect.width
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(WORK / (name + ".png"))
        if not paper:
            page.get_pixmap(matrix=pymupdf.Matrix(2*zoom, 2*zoom)).save(ASSETS / (name + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-renders", action="store_true")
    args = parser.parse_args()
    suite = read(OUT)
    fold = read(OUT.parent / "fold-comparison.json")["methods"]["student"]
    assert fold["positions_sha256"] == suite["cases"]["robot-square"]["methods"]["student"]["positions_sha256"]
    assert suite["summary"] == summarize(suite["cases"])
    assert suite["setup"]["methods"]["student"]["passes"] == 5 and len(suite["cases"]) == 9
    assert fold["four_layers"] == suite["cases"]["robot-square"]["methods"]["student"]["four_layers"]
    if not args.reuse_renders:
        prepare(suite)
    register_fonts(Path(__file__).read_text(encoding="utf8"))
    compose(suite, fold)
    compose(suite, fold, korean=True)
    compose(suite, fold, paper=True)

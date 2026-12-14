"""Build the LiNE visual abstract from stored evaluation geometry and audited metrics."""
import json
from pathlib import Path
from statistics import median

import numpy as np
import pyvista as pv
import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from render_nedo_robot_demo import RobotGeometry
from run_nedo_robot_demo import load_mujoco, to_world
from run_nedo_robot_dangle import SCENE as DANGLE
from run_nedo_robot_skirt import SCENE as SKIRT
from run_nedo_robot_tshirt_lift import SCENE as SHIRT
from run_nedo_robot_four_layer import OUTPUT as SQUARE
from line_visual_comparison import KEYS, tracks

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "docs/benchmarks/v0.19b-500"
RUN = ROOT / "outputs/line-v019b/test-500"
WORK = ROOT / "outputs/line-visual"
ASSETS = ROOT / "docs/assets"
SCENES = [
    ("robot-tshirt-neck-lift", SHIRT, 1.65, "#ff9b07", (.23, -1.8, 1.15), "Neckline pull"),
    ("robot-dangle", DANGLE, 1.50, "#00b59c", (1.3, -.6, .42), "Single-point lift"),
    ("robot-skirt", SKIRT, 3.50, "#f22b78", (1.8, -.33, .52), "Skirt lift"),
    ("robot-square", SQUARE, 1.10, "#0689f6", (-1.8, -.28, 1.12), "Bimanual fold"),
]
TIMES = [1.5, 3., 4.5, 6.]


def geometry(path):
    with np.load(path / "rollout.npz") as data:
        return {k: data[k] for k in ("student_positions", "faces", "qpos", "time_s")}


def frame(data, sec):
    ix = int(np.abs(data["time_s"] - sec).argmin())
    assert abs(data["time_s"][ix] - sec) < 1e-5
    return ix


def render(data, name, sec, color, direction, scene=None, camera_bounds=None):
    i = frame(data, sec)
    cloth = to_world(data["student_positions"][i])
    triangles = np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel()
    mesh = pv.PolyData(cloth, triangles)
    mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
    size = (1440, 1120) if scene else (960, 776)
    plot = pv.Plotter(off_screen=True, window_size=size)
    plot.set_background("white")
    plot.ren_win.SetMultiSamples(8)
    actor = plot.add_mesh(mesh, color=color, show_edges=False, ambient=.26, diffuse=.83,
                          specular=.12, specular_power=24)
    actor.prop.interpolation = "phong"
    points = [cloth]
    if scene:
        mj = load_mujoco()
        robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(scene / "workcell.xml")))
        xyz = robot.points(data["qpos"][i])
        points.append(xyz)
        arm = pv.PolyData(xyz, robot.faces)
        arm.cell_data["colors"] = robot.rgb
        plot.add_mesh(arm, scalars="colors", rgb=True, smooth_shading=True, ambient=.28,
                      diffuse=.72, specular=.24, specular_power=24)
        config = json.loads((scene / "robot_metrics.json").read_bytes())
        if config.get("visible_worktable", True):
            z = config["support_height_m"]
            table = pv.Box(bounds=(*config["support_x_m"], *config["support_y_m"], z-.030, z))
            plot.add_mesh(table, color="#dbe4e9", ambient=.55, diffuse=.48)
            points.append(table.points)
    else:
        # Use a single camera and scale for the whole sequence.
        points = [camera_bounds]
    xyz = np.vstack(points)
    axis = direction / np.linalg.norm(direction)
    right = np.cross([0, 0, 1], axis)
    right /= np.linalg.norm(right)
    up = np.cross(axis, right)
    basis = np.stack((right, up, axis)).T
    proj = xyz @ basis
    ctr = basis @ ((proj.max(0) + proj.min(0)) / 2)
    plot.camera_position = (ctr + 4 * axis, ctr, up)
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = .525 * max(np.ptp(proj[:, 1]), np.ptp(proj[:, 0]) * size[1] / size[0])
    plot.screenshot(WORK / f"{name}.png")
    plot.close()


def prepare(report):
    WORK.mkdir(exist_ok=True, parents=True)
    for key, scene, t, color, direction, _ in SCENES:
        data = geometry(RUN / Path(report["cases"][key]["gif"]).parent)
        render(data, key, t, color, direction, scene)
    geo = tracks()
    frames = [frame(geo, t) for t in TIMES]
    bounds = to_world(np.vstack([geo[k][frames] for k in KEYS])).reshape(-1, 3)
    for k in KEYS:
        archived = dict(geo, student_positions=geo[k])
        for j, sec in enumerate(TIMES):
            render(archived, f"{k}-fold-{j}", sec, "#0689f6", (1.4, -.6, 1.8), camera_bounds=bounds)


def register_fonts():
    """Embed the repository's Pretendard (fontTools with Brotli support)."""
    from fontTools.ttLib import TTFont as VariableFont
    from fontTools.varLib.instancer import instantiateVariableFont
    from fontTools.subset import Subsetter

    source = ROOT / "dashboard/fonts/PretendardVariable.woff2"
    alphabet = Path(__file__).read_text(encoding="utf8") + "".join(map(chr, range(32, 127)))
    for name, weight in (("Text", 490), ("Bold", 720), ("Black", 840)):
        font = VariableFont(source)
        font.flavor = None
        subset = Subsetter()
        subset.populate(text=alphabet)
        subset.subset(font)
        instantiateVariableFont(font, {"wght": weight}, inplace=True)
        path = WORK / (name + ".ttf")
        font["name"].setName("Pretendard-" + name, 6, 3, 1, 0x409)
        font.save(path)
        pdfmetrics.registerFont(TTFont(name, str(path)))


INK, MUTED, HAIR = "#10253c", "#475e72", "#cfdae2"
BLUE, GREEN, RED = "#006bc5", "#007f76", "#bd4433"
WIDTH, HEIGHT = 1600, 1167
TITLE = "LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation"


def compose(report, comparison, korean=False, paper=False):
    suffix = "-figure1" if paper else "-ko" if korean else ""
    stem = "line-v019b-abstract" + suffix
    path = ASSETS / (stem + ".pdf")
    # The paper variant omits the title and is sized to 178 mm at its native scale.
    trim = 122 if paper else 0
    scale = 178 / 25.4 * 72 / WIDTH
    c = Canvas(str(path), pagesize=(WIDTH * scale, (HEIGHT - trim) * scale),
               invariant=1, pageCompression=1)
    c.setTitle(TITLE)
    c.setAuthor("Sim2PhysicalAI")
    c.scale(scale, scale)
    c.setFillColor(HexColor("#ffffff"))
    c.rect(0, 0, WIDTH, HEIGHT, stroke=0, fill=1)

    def label(x, y, words, size, face="Text", color=INK, align="left", limit=None):
        if limit:
            size = min(size, size * limit / pdfmetrics.stringWidth(words, face, size))
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](x, HEIGHT-y, words)

    def line(x1, y1, x2, y2, color=HAIR, width=1.7):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x1, HEIGHT-y1, x2, HEIGHT-y2)

    def pic(name, cx, cy, w, h):
        c.drawImage(str(WORK / f"{name}.png"), cx-w/2, HEIGHT-cy-h/2, w, h)

    def loc(english, korean_text):
        return korean_text if korean else english

    if not paper:
        label(32, 80, "LiNE", 78, "Black", BLUE)
        line(233, 26, 233, 92, HAIR, 2.5)
        label(265, 53, TITLE.split(": ")[1], 36, "Bold", limit=1303)
        label(266, 92, loc("Five updates per physics step with one shared graph neural network",
                           "하나의 그래프 신경망으로 물리 스텝마다 정점 변위를 다섯 번 갱신한다"), 25, color=MUTED)
        label(1566, 92, loc("v0.19B   /   step 500", "v0.19B   /   500스텝"), 23, "Bold", BLUE, "right")
        line(32, 118, 1568, 118)

    # The top row is LiNE only. All comparisons below use exactly one square-fold scene.
    for j, (key, _, _, _, _, title) in enumerate(SCENES):
        x = (207, 578, 976, 1380)[j]
        h = (238, 222, 235, 239)[j]
        pic(key, x, 248, h * 1440/1120, h)
        text = loc(title, ("티셔츠 목둘레 당기기", "한 점 매달기", "스커트 들기", "양팔 사각 천 접기")[j])
        label(x, 394, text, 27, "Bold", align="center")

    colors = {"student": BLUE, "teacher10": "#485773", "vbd": "#007b70"}
    line(32, 417, 1568, 417, INK, 2)
    label(34, 459, loc("Bimanual fold", "양팔 사각 천 접기"), 33, "Bold")
    label(1566, 457, loc("1,089 vertices   /   1,800 steps   /   Same robot motion   /   300 Hz",
                         "정점 1,089개   /   물리 스텝 1,800회   /   동일 로봇 궤적   /   300 Hz"),
          24, color=MUTED, align="right")
    paired = comparison["methods"]
    steps = comparison["physics_steps"]
    for i, key in enumerate(KEYS[1:]):
        # Each delta has its own denominator. Never compare the fast case with a suite median.
        x = 32 + 777*i
        c.setFillColor(HexColor(("#eef4fd", "#eaf7f4")[i]))
        c.roundRect(x, HEIGHT-568, 758, 89, 10, stroke=0, fill=1)
        base = paired[key]
        pct = comparison["line_p95_reduction_pct"][key]
        label(x+21, 519, "LiNE vs. " + base["label"], 33, "Black", colors[key])
        label(x+22, 550, loc("Step p95", "스텝 p95") + f"   {base['p95_ms']:.2f} → {paired['student']['p95_ms']:.2f} ms",
              23, color=INK)
        change = loc("lower", "단축") if pct >= 0 else loc("higher", "증가")
        label(x+734, 540, f"{abs(pct):.1f}% " + change, 46, "Black", BLUE if pct >= 0 else RED, "right", 342)

    xs = [257, 415, 573, 731]
    label(36, 611, loc("Solver", "솔버"), 24, "Bold", MUTED)
    for x, sec in zip(xs, TIMES):
        label(x, 611, f"{sec:.1f} s", 24, "Bold", MUTED, "center")
    for x, words in ((925, loc("4 layers", "4겹 지점")),
                     (1148, loc("Unsafe paths", "위험 구간")),
                     (1434, loc("Step p95 (ms)", "스텝 p95 (ms)"))):
        label(x, 611, words, 24, "Bold", MUTED, "center")
    line(32, 625, 1568, 625)
    lo, hi = 1310, 1552
    max_ms = max(t["p95_ms"] for row in paired.values() for t in row["timing_runs"])
    for i, key in enumerate(KEYS):
        row = paired[key]
        color = colors[key]
        y = 690 + i*130
        line(33, y-51, 33, y+51, color, 7)
        label(55, y-2, row["label"], 36, "Black", color)
        caption = loc("5 calls", "5회 호출") if key == "student" else row["iterations"]
        label(56, y+30, caption, 22, "Text", MUTED)
        for j, x in enumerate(xs):
            pic(f"{key}-fold-{j}", x, y, 149, 149*776/960)
        # Blue sites have exactly four intersections. Orange marks under- or over-folding.
        for (r, col), layers in np.ndenumerate(row["layer_map"]):
            c.setFillColor(HexColor("#2678bb" if layers == 4 else "#ed7d37"))
            c.circle(834+col*12, HEIGHT-(y-36+r*12), 4.9, fill=1, stroke=0)
        label(972, y+10, f"{row['four_layers']}/49", 30, "Bold", INK, "center")
        label(1148, y-5, f"{row['unsafe_paths']:,} / {steps:,}", 26, "Bold", INK, "center")
        start, end = 1040, 1256
        line(start, y+22, end, y+22, "#e3ebf2", 19)
        for a, b in row["unsafe_ranges"]:
            line(start+(end-start)*a/steps, y+22, start+(end-start)*b/steps, y+22, RED, 19)
        times = [t["p95_ms"] for t in row["timing_runs"]]
        label(lo, y-5, f"{row['p95_ms']:.2f}", 31, "Black", color)
        label(hi, y-5, f"{min(times):.1f}–{max(times):.1f}", 21, "Text", MUTED, "right")
        line(lo, y+22, hi, y+22, "#e3ebf2", 19)
        line(lo, y+22, lo+(hi-lo)*row["p95_ms"]/max_ms, y+22, color, 19)
        line(32, y+65, 1568, y+65)

    label(34, 1051, loc("Orange dots mark counts other than 4", "주황색 점은 4겹이 아닌 지점"), 22, "Bold", "#ac4b12")
    label(785, 1051, loc("Red marks self or robot crossings over 6 s", "빨간색 띠는 6초 동안의 자기 또는 로봇 교차"), 22, "Bold", RED, "center")
    label(1567, 1051, loc("Median and range of 3 p95 runs", "3회 측정한 p95의 중앙값과 범위"), 22, "Text", MUTED, "right")
    line(32, 1073, 1568, 1073, INK, 2)
    cases = list(report["cases"].values())
    strict = sum(r["line_zero_crossings"] for r in cases)
    speed = 100 * (1 - median(r["line_p95_ratio"] for r in cases))
    methods = report["setup"]["methods"]
    params = 100 * (1 - methods["student"]["parameters"] / methods["teacher10"]["parameters"])
    label(34, 1116, loc("9-scene benchmark", "보류 9개 장면 평가"), 25, "Bold")
    label(34, 1147, "LiNE vs. NeDO", 23, "Bold", MUTED)
    for x, value, text1, text2, color in [
            (318, f"{params:.1f}%", loc("fewer parameters", "파라미터 감소"),
             f"{methods['teacher10']['parameters']:,} → {methods['student']['parameters']:,}", BLUE),
            (760, f"{speed:.1f}%", loc("lower step p95", "스텝 p95 단축"),
             loc("scene-wise median", "장면별 단축률 중앙값"), BLUE),
            (1222, f"{strict}/{len(cases)}", loc("LiNE scenes passed", "LiNE 무관통 장면"),
             loc("all crossing checks", "내부 경로 포함"), GREEN)]:
        line(x-25, 1094, x-25, 1149)
        label(x, 1139, value, 47, "Black", color)
        x += 103 if "/" in value else 172
        label(x, 1116, text1, 24, "Bold")
        label(x, 1147, text2, 22, color=MUTED)
    c.save()
    with pymupdf.open(path) as pdf:
        page = pdf[0]
        zoom = WIDTH/page.rect.width
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(WORK / (stem + ".png"))
        if not paper:
            page.get_pixmap(matrix=pymupdf.Matrix(2*zoom, 2*zoom)).save(ASSETS / (stem + ".png"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-renders", action="store_true")
    args = parser.parse_args()
    results = json.loads((RELEASE / "results.json").read_bytes())
    if not args.reuse_renders:
        prepare(results)
    comparison = json.loads((RELEASE / "fold-comparison.json").read_bytes())
    register_fonts()
    compose(results, comparison)
    compose(results, comparison, korean=True)
    compose(results, comparison, paper=True)

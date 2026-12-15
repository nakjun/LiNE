"""Build the LiNE visual abstract from stored evaluation geometry and audited metrics."""
import json
from pathlib import Path
from hashlib import sha256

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
from line_visual_comparison import KEYS, NAMES, tracks
from report_line_three_way import CASES, COLORS, ORDER, OUT, load_tracks, read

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
        data = load_tracks(key, report["cases"][key])
        data["student_positions"] = data["student"]
        render(data, key, t, color, direction, scene)
    geo = tracks()
    frames = [frame(geo, t) for t in TIMES]
    bounds = to_world(np.vstack([geo[k][frames] for k in KEYS])).reshape(-1, 3)
    for k in KEYS:
        archived = dict(geo, student_positions=geo[k])
        render(archived, f"{k}-fold-3", TIMES[-1], "#0689f6", (1.4, -.6, 1.8), camera_bounds=bounds)


def register_fonts(extra_text=""):
    """Embed the repository's Pretendard (fontTools with Brotli support)."""
    from fontTools.ttLib import TTFont as VariableFont
    from fontTools.varLib.instancer import instantiateVariableFont
    from fontTools.subset import Subsetter

    source = ROOT / "dashboard/fonts/PretendardVariable.woff2"
    alphabet = Path(__file__).read_text(encoding="utf8") + extra_text + "".join(map(chr, range(32, 127)))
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
BLUE, RED = COLORS["student"], "#bd4433"
WIDTH, HEIGHT = 1600, 1388
TITLE = "LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation"


def compose(suite, comparison, korean=False, paper=False):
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

    # Top row shows LiNE. All comparisons use a separate replay at the same simulation time.
    for j, (key, _, _, _, _, title) in enumerate(SCENES):
        x = (207, 578, 976, 1380)[j]
        h = (238, 222, 235, 239)[j]
        pic(key, x, 248, h * 1440/1120, h)
        text = loc(title, ("티셔츠 목둘레 당기기", "한 점 매달기", "스커트 들기", "양팔 사각 천 접기")[j])
        label(x, 394, text, 27, "Bold", align="center")

    summary = suite["summary"]
    cases = suite["cases"]
    line(32, 417, 1568, 417, INK, 2)
    label(34, 458, loc("Nine held-out scenes", "보류 장면 9개"), 33, "Bold")
    label(1566, 456, loc("Median of scene-wise p95 reductions   /   3 runs per solver   /   RTX 3070 Laptop GPU",
                         "장면별 스텝 p95 단축률의 중앙값   /   솔버별 3회 측정   /   RTX 3070 Laptop GPU"),
          24, color=MUTED, align="right")
    for i, key in enumerate(ORDER[:2]):
        x = 32 + 777*i
        c.setFillColor(HexColor(("#eef4fd", "#eaf7f4")[i]))
        c.roundRect(x, HEIGHT-568, 758, 89, 10, stroke=0, fill=1)
        base = summary[key]
        pct = base["median_line_reduction_pct"]
        label(x+21, 518, "LiNE vs. " + NAMES[key], 33, "Black", COLORS[key])
        wins = base["line_faster"]
        label(x+22, 550, loc(f"Lower p95 in {wins}/9 scenes", f"9개 중 {wins}개 장면에서 p95 감소"),
              23, color=INK)
        change = loc("lower", "단축") if pct >= 0 else loc("higher", "증가")
        label(x+734, 540, f"{abs(pct):.1f}% " + change, 46, "Black", BLUE if pct >= 0 else RED, "right", 342)

    names = ("대각선 접기·밀기", "시차 비틀기", "펼쳤다 다시 접기", "깃발 교차축 접기",
             "깃발 비대칭 접기", "한 점 매달기", "스커트 들기", "양팔 사각 천 접기", "티셔츠 목둘레 당기기")
    label(34, 612, loc("Scene", "장면"), 26, "Bold")
    label(315, 612, loc("Steps", "스텝 수"), 23, "Bold", MUTED, "center")
    label(643, 612, loc("Step p95 (ms)", "스텝 p95 (ms)"), 26, "Bold", INK, "center")
    label(1247, 612, loc("Unsafe intervals (%)", "위험 구간 비율 (%)"), 26, "Bold", INK, "center")
    speed_x, risk_x = (459, 641, 823), (1036, 1246, 1456)
    for k, sx, rx in zip(ORDER, speed_x, risk_x):
        for x in (sx, rx):
            label(x, 650, NAMES[k], 25, "Black", COLORS[k], "center")
    line(32, 665, 1568, 665)
    peak = max(m["p95_ms"] for case in cases.values() for m in case["methods"].values())
    for j, (name, case) in enumerate(cases.items()):
        y = 688 + 45*j
        if j % 2 == 0:
            c.setFillColor(HexColor("#f6f9fc"))
            c.rect(32, HEIGHT-y-22, 1536, 44, stroke=0, fill=1)
        label(35, y+8, loc(CASES[name].replace("\n", " "), names[j]), 24, "Bold", limit=228)
        steps = case["physics_steps"]
        label(315, y+8, f"{steps:,}", 23, "Text", MUTED, "center")
        for k, sx, rx in zip(ORDER, speed_x, risk_x):
            row = case["methods"][k]
            color = COLORS[k]
            elapsed = row["p95_ms"]
            line(sx-76, y, sx+1, y, "#e1e9f0", 13)
            line(sx-76, y, sx-76+77*elapsed/peak, y, color, 13)
            label(sx+76, y+8, f"{elapsed:.2f}", 24, "Bold", color, "right")
            # Every timeline maps [0, scene duration] to the same width.
            a0, width = rx-88, 103
            line(a0, y, a0+width, y, "#dbe6ed", 15)
            for a, b in row["unsafe_ranges"]:
                line(a0+width*a/steps, y, a0+width*b/steps, y, RED, 15)
            rate = 100*row["unsafe_paths"]/steps
            label(rx+86, y+8, f"{rate:.1f}", 24, "Bold", RED if rate else MUTED, "right")
    for x in (367, 920):
        line(x, 587, x, 1070)
    line(32, 1071, 1568, 1071)
    label(34, 1105, loc("NeDO 10 + DAT    /    VBD 5 + DAT    /    LiNE 5", "NeDO 10회 + DAT    /    VBD 5회 + DAT    /    LiNE 5회"),
          22, "Bold", MUTED)
    label(1567, 1105, loc("Red marks self, robot or table crossings over time in one replay.",
                          "빨간색은 한 번의 재생에서 자기·로봇·작업대 교차가 발생한 시간대다."),
          22, "Bold", RED, "right", 867)
    line(32, 1130, 1568, 1130, INK, 2)
    label(34, 1173, loc("Bimanual fold at 6.0 s", "양팔 사각 천 접기 · 6.0초"), 30, "Bold")
    label(1567, 1171, loc("Blue dots mark four layers. Orange dots mark other layer counts.",
                          "파란 점은 4겹, 주황색 점은 4겹이 아닌 측정 지점이다."),
          23, color=MUTED, align="right")
    for i, key in enumerate(ORDER):
        row = comparison["methods"][key]
        x = 34 + 517*i
        if i:
            line(x-12, 1201, x-12, 1361)
        label(x+10, 1255, NAMES[key], 32, "Black", COLORS[key])
        label(x+10, 1306, f"{row['four_layers']}/49", 34, "Bold")
        pic(f"{key}-fold-3", x+231, 1283, 226, 226*776/960)
        for (r, col), layers in np.ndenumerate(row["layer_map"]):
            c.setFillColor(HexColor("#2678bb" if layers == 4 else "#ed7d37"))
            c.circle(x+369+col*18, HEIGHT-(1228+r*18), 7.1, fill=1, stroke=0)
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
    suite = read(OUT)
    comparison = read(RELEASE / "fold-comparison.json")
    assert list(CASES) == suite["scene_order"]
    for k in KEYS:
        assert comparison["methods"][k]["positions_sha256"] == suite["cases"]["robot-square"]["methods"][k]["positions_sha256"]
    for key, *_ in SCENES:
        data = load_tracks(key, results["cases"][key])
        assert sha256(data["student"].tobytes()).hexdigest() == suite["cases"][key]["methods"]["student"]["positions_sha256"]
        if args.reuse_renders:
            with np.load(RUN / Path(results["cases"][key]["gif"]).parent / "rollout.npz") as saved:
                np.testing.assert_array_equal(saved["student_positions"], data["student"])
    if not args.reuse_renders:
        prepare(results)
    register_fonts()
    compose(suite, comparison)
    compose(suite, comparison, korean=True)
    compose(suite, comparison, paper=True)

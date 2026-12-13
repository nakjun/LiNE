"""Publish three synchronized GIFs from one live snapshot or a completed validation."""
import argparse
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from line_v017_common import ROOT, DATA, PRIOR, atomic
from line_validation_assets import file_digest
from replay_line_v014c_confirmation import read
from render_nedo_robot_demo import RobotGeometry, font, make_panel, load_mujoco, to_world
from render_line_v014c_confirmation import CASES, INK, MUTED, ACCENT

RUN = ROOT / "outputs/line-v018"
VERSION = "v0.18"
TAG = "v018"
OUT = RUN / "previews"
WIDTH, HEIGHT, HEADER = 360, 330, 60


def render(folder, source, row, spec, step):
    slug, title, _, color, direction = spec
    name = row["name"]
    assert name.startswith(slug) and row["split"] == "validation"
    rig = (DATA/row["colliders"]).resolve().parent
    assert file_digest(DATA/row["colliders"]) == row["colliders_sha256"]
    with np.load(DATA/row["episode"]) as cloth, np.load(DATA/row["colliders"]) as body:
        t, faces, grip = cloth["time_s"], cloth["faces"], cloth["active_grasp"]
        np.testing.assert_array_equal(t,body["time_s"])
        qpos = body["qpos"]
    poses = []
    for path in (RUN/"references", PRIOR/"validation/baseline", source):
        with np.load(path/f"{name}.npz") as f:
            poses.append(f["positions"])
            if "valid" in f:
                valid = f["valid"]
    assert all(p.shape == (len(t),row["vertices"],3) and np.isfinite(p).all() for p in poses)
    mj = load_mujoco()
    robot = RobotGeometry(mj,mj.MjModel.from_xml_path(str(rig/"workcell.xml")))
    fixture = read(rig/"robot_metrics.json") | {"visible_worktable":False}
    xyz = to_world(np.stack(poses))
    center = (xyz.min((0,1,2))+xyz.max((0,1,2)))/2
    normal = np.array(direction)/np.linalg.norm(direction)
    right = np.cross([0,0,1],normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal,right)
    scale = 1.12*max(abs((xyz-center)@up).max(), abs((xyz-center)@right).max()*HEIGHT/WIDTH)
    labels = ["Newton VBD", "LiNE v0.14C", "LiNE " + VERSION]
    width = WIDTH*3
    base = Image.new("RGB",(width,HEIGHT+HEADER+54),"white")
    draw = ImageDraw.Draw(base)
    plot = pv.Plotter(shape=(1,3),window_size=(width,HEIGHT),off_screen=True,border=False)
    plot.ren_win.SetMultiSamples(0)
    panels = []
    frames = []
    ticks = np.linspace(0,len(t)-1,round((t[-1]-t[0])*40)+1).round().astype(int)
    try:
        for col,label in enumerate(labels):
            plot.subplot(0,col)
            panels.append(make_panel(plot,robot,robot.points(qpos[0]),dict(positions=poses[col],faces=faces),
                                     fixture,cloth_color=color))
            plot.camera_position = [center+normal*3,center,(0,0,1)]
            plot.camera.parallel_scale = scale
            plot.set_background("#EDF2F5")
            draw.text((col*WIDTH+14,16),label,font=font(23,bold=True),fill=ACCENT if col==2 else INK)
            if col:
                extra = f"Step {step:,}" if col==2 else "Baseline"
                draw.text(((col+1)*WIDTH-15,22),extra,font=font(16,bold=True),fill=MUTED,anchor="ra")
        y = HEADER+HEIGHT
        draw.text((14,y+14),title,font=font(19,bold=True),fill=INK)
        draw.text((width-15,y+15),"0.5x    /    300 Hz",font=font(17),fill=MUTED,anchor="ra")
        for i in ticks:
            points = robot.points(qpos[i])
            for col,(body,mesh) in enumerate(panels):
                plot.subplot(0,col)
                body.points = points.copy()
                mesh.points = xyz[col,i].copy()
                mesh.compute_normals(cell_normals=False,consistent_normals=False,inplace=True)
                plot.reset_camera_clipping_range()
            plot.render()
            image = base.copy()
            image.paste(Image.fromarray(plot.screenshot(return_img=True)),(0,HEADER))
            draw = ImageDraw.Draw(image)
            for x in (WIDTH,2*WIDTH):
                draw.line((x,HEADER,x,y),fill="white",width=3)
            draw.text((WIDTH-15,22),"Valid" if valid[i] else "Excluded",font=font(16,bold=True),
                      fill=ACCENT if valid[i] else "#AA4418",anchor="ra")
            draw.text((width//2,y+14),f"{t[i]:.2f} s     /     {int(grip[i].sum())} grasped",
                      font=font(18,bold=True),fill=INK,anchor="ma")
            draw.rectangle((0,y+49,round((width-1)*i/(len(t)-1)),y+53),fill=ACCENT)
            frames.append(image.quantize(colors=256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE))
    finally:
        plot.close()
    tmp = folder/f"{slug}.tmp.gif"
    frames[0].save(tmp,save_all=True,append_images=frames[1:],loop=0,optimize=False,
                   duration=[50]*(len(frames)-1)+[850])
    with Image.open(tmp) as saved:
        assert saved.n_frames==len(frames) and saved.info["loop"]==0
        saved.seek(len(frames)-1)
        saved.load()
    tmp.replace(folder/f"{slug}.gif")
    print("Rendered",step,name,len(frames),flush=True)
    return dict(slug=slug,name=name,frames=len(frames),valid=int(valid.sum()),total=len(t))


def publish(step,validation):
    folder = OUT/f"{step:06d}"
    folder.mkdir(exist_ok=True,parents=True)
    cfg = read(RUN/"references/manifest.json")["config"]
    assert file_digest(DATA/"dataset.json")==cfg["dataset_sha256"]
    names = cfg["selection"]
    if validation:
        source = RUN/"validation"/f"{TAG}-{step:06d}"
        evidence = read(RUN/"validation"/f"decision-{step:06d}.json")
        digest = file_digest(RUN/f"step-{step:06d}.pt")
        assert digest==evidence["checkpoint_sha256"]==read(source/"summary.json")["config"]["sha256"]
        assert evidence["step"]==step and set(evidence["cases"])==set(names)
    else:
        source = folder
        evidence = read(folder/"capture.json")
        assert evidence["step"]==step and set(evidence["cases"])==set(names)
        digest = evidence["sha256"]
        for name in names:
            assert file_digest(source/f"{name}.npz")==evidence["cases"][name]
    rows = {r["name"]:r for r in read(DATA/"dataset.json")["episodes"]}
    scenes = [render(folder,source,rows[name],spec,step) for name,spec in zip(names,CASES,strict=True)]
    result = dict(step=step,sha256=digest,validation=validation,scenes=scenes)
    atomic(folder/"ready.json",result)
    latest = OUT/"latest.json"
    if not latest.exists() or read(latest)["step"]<=step:
        atomic(latest,result)


def watch():
    # Read completed validation rollouts; never import PyTorch or start a second training job.
    while True:
        try:
            latest = read(OUT/"latest.json")["step"] if (OUT/"latest.json").exists() else 0
            decision = RUN/"validation-latest.json"
            if decision.exists():
                step = read(decision)["step"]
                if step>latest and (RUN/"validation"/f"decision-{step:06d}.json").exists():
                    publish(step,True)
            if (RUN/"completion.json").exists() or (RUN/"training-stop").exists():
                return
        except Exception:
            traceback.print_exc()
            time.sleep(120)
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture",type=int)
    group.add_argument("--validation",type=int)
    group.add_argument("--watch",action="store_true")
    args = parser.parse_args()
    if args.refine:
        RUN = ROOT / "outputs/line-v018b"
        OUT = RUN / "previews"
        VERSION, TAG = "v0.18B", "v018b"
    if args.watch:
        watch()
    else:
        publish(args.capture or args.validation,args.validation is not None)

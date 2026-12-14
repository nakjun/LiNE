"""Render both 9k control policies with the same camera, clock and LiNE weights."""
import json
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw

from render_nedo_robot_demo import RobotGeometry, font, load_mujoco, make_panel, to_world
from replay_line_regrasp import ROOT, DATA, RUN


def render(folder):
    meta = json.loads((folder/'result.json').read_bytes())
    name = meta['case']
    tag = f"{meta['step']:06d}"
    validation = RUN/'validation'
    original = json.loads((validation/f'decision-{tag}.json').read_bytes())
    assert original['checkpoint_sha256'] == meta['sha256']
    row = next(r for r in json.loads((DATA/'dataset.json').read_bytes())['episodes'] if r['name']==name)
    rig = (DATA/row['colliders']).resolve().parent
    with np.load(folder/'trajectory.npz') as new, np.load(validation/f'v018b-{tag}'/f'{name}.npz') as old, \
         np.load(rig/'robot_motion.npz') as motion, np.load(DATA/row['episode']) as control:
        qpos = [motion['qpos'], new['qpos']]
        xyz = np.stack([old['positions'],new['positions']])
        b = new['grasp_ids'][1]
        active = np.array([control['active_grasp'][:,b],new['active_grasp'][:,b]])
        faces, t = new['faces'],new['time_s']
        np.testing.assert_array_equal(control['time_s'],t)
        np.testing.assert_array_equal(motion['time_s'],t)
    mj = load_mujoco()
    robot = RobotGeometry(mj,mj.MjModel.from_xml_path(str(rig/'workcell.xml')))
    fixture = json.loads((rig/'robot_metrics.json').read_bytes()) | {'visible_worktable':False}
    w,h,head,foot = 468,390,76,64
    ink,grey,green,orange = '#102938','#49616D','#006F65','#BF4616'
    plot = pv.Plotter(shape=(1,2),window_size=(2*w,h),off_screen=True,border=False)
    plot.ren_win.SetMultiSamples(0)
    pos = to_world(xyz)
    normal = np.array([1.,-.42,.84])
    normal /= np.linalg.norm(normal)
    right = np.cross([0,0,1],normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal,right)
    center = (pos.max((0,1,2))+pos.min((0,1,2)))/2 + [0,0,.05]
    scale = 1.10*max(abs((pos-center)@up).max(),abs((pos-center)@right).max()*h/w)
    base = Image.new('RGB',(2*w,head+h+foot),'white')
    draw = ImageDraw.Draw(base)
    panels, frames, duration = [],[],[]
    old_k,new_k = meta['old_arm_b_start'],meta['events'][0]['frame']
    jumps = [meta['old_jump_mm'],meta['new_jump_mm']]
    for j,title in enumerate(['Scheduled attachment','Track and pinch']):
        plot.subplot(0,j)
        panels.append(make_panel(plot,robot,robot.points(qpos[j][0]),dict(positions=xyz[j],faces=faces),
                                 fixture,cloth_color='#0075DA'))
        plot.camera_position = [center+normal*3,center,(0,0,1)]
        plot.camera.parallel_scale = scale
        plot.set_background('#ECF1F5')
        x = j*w+16
        draw.text((x,7),title,font=font(24,bold=True),fill=ink)
        draw.text((x,43),f'At grasp   /   {jumps[j]:.1f} mm jump',font=font(17,bold=True),
                  fill=[orange,green][j])
    f = head+h
    draw.text((16,f+15),f"LiNE v0.18B    /    Step {meta['step']:,}    /    Sequential fold",font=font(18,bold=True),fill=ink)
    ticks = np.unique(np.r_[np.arange(0,len(t),8),len(t)-1,old_k-1,old_k,new_k-1,new_k])
    try:
        for k in ticks:
            for j,(arm,sheet) in enumerate(panels):
                plot.subplot(0,j)
                arm.points = robot.points(qpos[j][k])
                sheet.points = pos[j,k].copy()
                sheet.compute_normals(cell_normals=False,consistent_normals=False,inplace=True)
                plot.reset_camera_clipping_range()
            plot.render()
            im = base.copy()
            im.paste(Image.fromarray(plot.screenshot(return_img=True)),(0,head))
            draw = ImageDraw.Draw(im)
            draw.line((w,head,w,f),fill='white',width=4)
            for j in range(2):
                held = active[j,k]
                label = 'B   HOLD' if held else ('B   OPEN' if not j or k>=new_k else 'B   TRACK')
                draw.text(((j+1)*w-16,17),label,anchor='ra',font=font(15,bold=True),fill=green if held else grey)
            draw.text((2*w-16,f+15),f'{t[k]:.3f} s    /    Frame {k:03d}',font=font(18),anchor='ra',fill=grey)
            draw.rectangle((0,f+foot-5,int(2*w*t[k]/t[-1]),f+foot),fill=green)
            frames.append(im.quantize(colors=256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE))
            duration.append(650 if k==ticks[-1] else 380 if k in (old_k-1,old_k,new_k) else 50)
            if k in (old_k-1,old_k,new_k,500):
                im.save(folder/f'frame-{k}.png')
    finally:
        plot.close()
    path = folder/f'LiNE-{tag}-regrasp.gif'
    frames[0].save(path,save_all=True,append_images=frames[1:],loop=0,duration=duration,optimize=False)
    with Image.open(path) as check:
        assert check.n_frames==len(ticks) and check.info['loop']==0
        check.seek(len(ticks)-1)
        check.load()
    print(path,len(ticks),path.stat().st_size)


if __name__=='__main__':
    render(ROOT/'outputs/line-regrasp')

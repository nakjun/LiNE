"""Show the LiNE tabletop replay from two synchronized directions."""
import argparse
import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from line_fold_validation import DATA, ROOT, NAME, PROTOCOL, file_digest, read, inputs_for
from render_nedo_robot_demo import RobotGeometry, font, load_mujoco, make_panel, to_world
from render_line_v014c_confirmation import INK, MUTED, ACCENT
from line_v017_common import atomic


def detail(step,right_edge=False,publish=True,run=None):
    if right_edge:
        run = run or ROOT/'outputs/line-v019'
        folder = run/'right-edge'/f'{step:06d}'
        path = folder/'motion.npz'
        cmd = read(folder/'report.json')
        assert file_digest(path)==cmd['trajectory_sha256'] and cmd['checkpoint']==file_digest(run/f'step-{step:06d}.pt')
        with np.load(path) as z:
            data = robot = dict(z)
    else:
        run = ROOT/'outputs/line-v018b'
        folder = run/PROTOCOL
        path = folder/f'{step:06d}.npz'
        report = read(path.with_suffix('.json'))
        cmd = read(folder/'commands.json')
        assert report['commands']==cmd and file_digest(path)==report['trajectory_sha256']
        data, robot = inputs_for(run)
    t = data['time_s']
    with np.load(path) as z:
        p, masks = z['positions'], z['masks']
    row = next(r for r in read(DATA/'dataset.json')['episodes'] if r['name']==NAME)
    rig = (DATA/row['colliders']).resolve().parent
    fixture = read(rig/'robot_metrics.json') | cmd['fixture']
    mj = load_mujoco()
    geometry = RobotGeometry(mj,mj.MjModel.from_xml_path(str(rig/'workcell.xml')))
    xyz = to_world(p)
    q = robot['qpos']
    w,h = 470,420
    base = Image.new('RGB',(w*2,h+115),'white')
    draw = ImageDraw.Draw(base)
    version = 'v0.19B' if run.name=='line-v019b' else 'v0.19' if right_edge else 'v0.18B'
    draw.text((17,15),f'LiNE {version}    /    Step {step:,}',fill=INK,font=font(23,bold=True))
    title = 'Right edge pickup' if right_edge else 'Sequential fold'
    draw.text((2*w-17,20),title+'     /     0.5x',anchor='ra',fill=MUTED,font=font(17))
    plot = pv.Plotter(shape=(1,2),window_size=(2*w,h),off_screen=True,border=False)
    center = np.array([-.097,0,fixture['support_height_m']+.046])
    panels,frames = [],[]
    begin,clear,grasp,end = (cmd[k] for k in ('first_release','first_clear','b_close','b_release'))
    ticks = np.unique(np.r_[np.arange(0,len(t),7.5).round().astype(int),len(t)-1,begin,clear,grasp-1,grasp,end])
    try:
        directions=(cmd.get('view',[-1.,.04,2.2]),[1.,-.38,.76])
        for j,direction in enumerate(directions):
            plot.subplot(0,j)
            panels.append(make_panel(plot,geometry,geometry.points(q[0]),dict(positions=p,faces=data['faces']),
                                     fixture,cloth_color='#007DDA'))
            plot.camera_position = [center+np.array(direction),center,(0,0,1)]
            plot.camera.parallel_scale = .365 if j==0 else .347
            plot.set_background('#EDF2F5')
        for k in ticks:
            points = geometry.points(q[k])
            for j,(body,mesh) in enumerate(panels):
                plot.subplot(0,j)
                body.points = points.copy()
                mesh.points = xyz[k].copy()
                mesh.compute_normals(cell_normals=False,consistent_normals=False,inplace=True)
                plot.reset_camera_clipping_range()
            plot.render()
            image = base.copy()
            image.paste(Image.fromarray(plot.screenshot(return_img=True)),(0,60))
            draw = ImageDraw.Draw(image)
            draw.line((w,60,w,h+60),fill='white',width=3)
            if right_edge and clear<=k<=grasp:
                ray=np.array(directions[0])
                normal=ray/np.linalg.norm(ray)
                horizontal=np.cross([0,0,1],normal)
                horizontal/=np.linalg.norm(horizontal)
                up=np.cross(normal,horizontal)
                rel=(xyz[k,cmd['result']['vertex']]-center)*h/(2*.365)
                u,v=w/2+rel@horizontal,60+h/2-rel@up
                draw.ellipse((u-10,v-10,u+10,v+10),outline='white',width=4)
                draw.ellipse((u-9,v-9,u+9,v+9),outline='#F65814',width=3)
                draw.text((16,74),f"Target    /    Vertex {cmd['result']['vertex']}",font=font(17,bold=True),
                          fill='#B53800',stroke_width=2,stroke_fill='white')
            state = ('A folds' if k<begin else 'A releases and retreats' if k<=clear else
                     'B approaches' if k<grasp else 'B releases and retreats' if k>=end else
                     'B folds' if masks[k].any() else 'B missed grasp')
            if right_edge and clear<=k<grasp:
                timing=cmd['result']
                state=('B finds the edge' if k<timing['travel'] else
                       'B moves across' if k<timing['above'] else
                       'B stops above target' if k<timing['down'] else
                       'B lowers vertically' if k<timing['touch'] else 'B closes fingers')
            draw.text((18,h+73),state,font=font(20,bold=True),fill=INK)
            active = next((a for a,i in zip('AB',data['grasp_ids']) if masks[k,i]),'None')
            draw.text((w+16,h+74),'Holding   /   '+active,font=font(18,bold=True),fill=ACCENT)
            draw.text((2*w-18,h+74),f'{t[k]:.2f} s',anchor='ra',font=font(18),fill=MUTED)
            draw.rectangle((0,h+110,round((w*2-1)*t[k]/t[-1]),h+114),fill=ACCENT)
            frames.append(image.quantize(colors=256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE))
    finally:
        plot.close()
    stamps = np.rint(t[ticks]*200).astype(int)
    duration = (10*np.diff(stamps)).tolist()+[850]
    out = folder/('right-edge.gif' if right_edge else f'LiNE-{step:06d}.gif')
    frames[0].save(out,save_all=True,append_images=frames[1:],duration=duration,optimize=False,loop=0)
    print(out,len(frames))
    if right_edge:
        with Image.open(out) as gif:
            assert gif.n_frames==len(frames) and gif.info['loop']==0
        latest = folder.parent/'latest.json'
        if publish and (not latest.exists() or read(latest)['step'] <= step):
            record = dict(step=step,sha256=file_digest(out),result=cmd['result'])
            if (folder/'comparison.json').exists():
                record['comparison'] = read(folder/'comparison.json')
            atomic(latest,record)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int,default=9000)
    parser.add_argument('--right-edge',action='store_true')
    args=parser.parse_args()
    detail(args.step,args.right_edge)

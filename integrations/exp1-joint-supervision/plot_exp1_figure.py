"""Publication figure from existing artifacts only; CPU plotting, no inference.

Panel A is a fresh-initialization supervision ablation, NOT stock HUGSIM.
Panel B is a separate pretrained scene-edit preview, NOT an ablation result.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors,cm
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT/'outputs/exp1_radar_vs_image/scene551_real_ablation/clean_rgb_start_20261124_v4/short'
DEFAULT_EDIT = ROOT/'outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase26/novel_view_position_swap_v1/scene551_ego_native3'
BLUE,ORANGE,INK = '#2166ac','#ba4e16','#202b38'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def geometry_stats(error):
    return dict(points=len(error),mae_m=float(np.abs(error).mean()),
        rmse_m=float(np.sqrt(np.mean(error**2))),p95_abs_m=float(np.percentile(np.abs(error),95)))


def inputs(run,edit,frame,camera,edit_frame):
    files = set()
    def load(path):
        files.add(Path(path))
        return read(path)
    summary = load(run/'summary.json')
    pair = load(run/'pair.json')
    protocol = load(run/'protocol.json')
    if not pair['passed'] or pair['steps_per_arm']!=300 or not pair['A_lidar_constructor_guard_enforced']:
        raise ValueError('Requires completed, matched clean 300-step arms')
    if [frame,camera] not in protocol['test_samples']:
        raise ValueError('Displayed sample must be a held-out native view')
    data = {}
    for arm in ['A','B']:
        receipt = load(run/'evaluation'/arm/'receipt.json')
        training = load(run/'short'/arm/'receipt.json')
        if receipt['fresh_gpu_native_renders']!=len(protocol['test_samples']) or not receipt['selected_tensors_exact']:
            raise ValueError('Independent native render/reload evidence missing')
        if training['steps']!=300 or training['enable_lidar']!=(arm=='B'):
            raise ValueError('Incorrect arm configuration')
        if sha(training['checkpoint']['path'])!=training['checkpoint']['sha256']:
            raise ValueError('Checkpoint differs from training receipt')
        all_errors = []
        for f,c in protocol['test_samples']:
            path = run/'evaluation'/arm/f'{f:03d}_{c}'/'geometry.npz'
            files.add(path)
            with np.load(path) as z:
                all_errors.append(z['error'].astype(np.float64))
        recomputed = geometry_stats(np.concatenate(all_errors))
        for key,value in recomputed.items():
            if not np.isclose(value,summary['arms'][arm]['geometry_pooled'][key],rtol=1e-7,atol=1e-7):
                raise ValueError('Summary geometry differs from saved residuals: '+arm+'/'+key)
        folder = run/'evaluation'/arm/f'{frame:03d}_{camera}'
        metrics = load(folder/'metrics.json')
        rgb,gt = [np.asarray(Image.open(folder/name).convert('RGB')) for name in ['rgb.png','gt.png']]
        files.update([folder/'rgb.png',folder/'gt.png'])
        with np.load(folder/'geometry.npz') as z:
            geo = {key:z[key].copy() for key in z.files}
        mse = np.mean((rgb.astype(np.float64)/255.-gt.astype(np.float64)/255.)**2)
        if not np.isclose(-10*np.log10(mse),metrics['psnr_db'],atol=1e-5):
            raise ValueError('Displayed RGB does not match saved PSNR')
        data[arm] = dict(rgb=rgb,gt=gt,geo=geo,metrics=metrics,training=training)
    if data['A']['training']['initial_tensor_sha256']!=data['B']['training']['initial_tensor_sha256']:
        raise ValueError('Initial trainable tensors differed')
    if data['A']['training']['selected_tensor_sha256']==data['B']['training']['selected_tensor_sha256']:
        raise ValueError('Actual trained parameters are identical')
    for key in ['pixel_yx','reference_z']:
        if not np.array_equal(data['A']['geo'][key],data['B']['geo'][key]):
            raise ValueError('A/B do not use identical measured-LiDAR support')
    if not np.array_equal(data['A']['gt'],data['B']['gt']):
        raise ValueError('A/B RGB ground truth differs')
    report = load(edit/'preview/report.json')
    geom_report = load(edit/'geometry_report.json')
    if not report['completed'] or not report['gpu_executed'] or not report['original_scene_restored']:
        raise ValueError('Edit preview lacks execution/restoration evidence')
    views = {}
    for variant in ['original','swapped']:
        record = next(r for r in report['records'] if r['source_frame']==edit_frame and r['camera_id']==0 and r['variant']==variant)
        path = edit/'preview'/f'{edit_frame:03d}_cam0_{variant}.png'
        if sha(path)!=record['image']['sha256']:
            raise ValueError('Scene-edit image differs from preview receipt')
        views[variant] = np.asarray(Image.open(path).convert('RGB'))
        files.add(path)
    api = load(ROOT/'integrations/scene-platform/validation_20261110.json')
    files.add(ROOT/'integrations/scene-platform/README.md')
    return summary,data,report,geom_report,views,api,files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--edit-run',type=Path,default=DEFAULT_EDIT)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/paper_figures/exp1_scene551_v1')
    parser.add_argument('--frame',type=int,default=10,help='Fixed prior display frame; no best-case search')
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--edit-frame',type=int,default=6)
    parser.add_argument('--dpi',type=int,default=400)
    args = parser.parse_args()
    run,edit,out = args.run.resolve(),args.edit_run.resolve(),args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    summary,data,edit_report,edit_geo,views,api,files = inputs(run,edit,args.frame,args.camera,args.edit_frame)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'text.color':INK,
        'axes.titleweight':'bold','axes.titlesize':15,'axes.titlepad':9,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig = plt.figure(figsize=(14.4,14.4),facecolor='white')
    fig.text(.045,.982,'Controllable depth supervision and scripted scene editing',fontsize=21,weight='bold',va='top')
    fig.text(.045,.948,'Waymo scene 551  |  measured LiDAR geometry  |  existing artifacts only',fontsize=12,color='#546172')
    fig.text(.045,.918,'(a) OFF / ON ablation: shared fresh random initialization, 300 updates per arm',fontsize=16,weight='bold')
    xs = [.045,.365,.685]
    def image_axes(x,y,title,image,color=INK,height=.18):
        ax = fig.add_axes([x,y,.27,height])
        ax.imshow(image)
        ax.set_title(title,color=color)
        ax.set_axis_off()
        return ax
    image_axes(xs[0],.711,'Recorded RGB reference',data['A']['gt'])
    image_axes(xs[1],.711,'Arm A  |  LiDAR supervision OFF',data['A']['rgb'],BLUE)
    image_axes(xs[2],.711,'Arm B  |  LiDAR supervision ON',data['B']['rgb'],ORANGE)
    fig.text(.5,.697,f'Frame {args.frame}, camera {args.camera}. Both static-SH renders remain under-trained; similar RGB is not evidence of high fidelity.',
             ha='center',fontsize=12,color='#7d461a')
    geometry = data['A']['geo']
    yy,xx = geometry['pixel_yx'].T
    gray = np.dot(data['A']['gt'][...,:3],[.2126,.7152,.0722])/255.
    norms = [colors.Normalize(0,80),colors.Normalize(0,80),colors.Normalize(0,80)]
    values = [geometry['reference_z'],np.abs(data['A']['geo']['error']),np.abs(data['B']['geo']['error'])]
    names = ['Measured LiDAR camera-Z','Absolute camera-Z error: A','Absolute camera-Z error: B']
    for i,(value,name) in enumerate(zip(values,names)):
        ax = fig.add_axes([xs[i],.477,.27,.18])
        ax.imshow(gray,cmap='gray',vmin=0,vmax=1,alpha=.2)
        ax.scatter(xx,yy,c=value,cmap='cividis' if i==0 else 'magma',norm=norms[i],s=.65,linewidths=0,rasterized=True)
        ax.set_xlim(-.5,gray.shape[1]-.5)
        ax.set_ylim(gray.shape[0]-.5,-.5)
        ax.set_aspect('equal')
        ax.set_axis_off()
        ax.set_title(name,color=[INK,BLUE,ORANGE][i])
    for bounds,cmap,label in [([.045,.457,.27,.009],'cividis','Reference Z (m)'),([.365,.457,.59,.009],'magma','Absolute error (m); same scale for A and B')]:
        cax = fig.add_axes(bounds)
        cb = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0,80),cmap=cmap),cax=cax,orientation='horizontal',ticks=[0,20,40,60,80],extend='max')
        cb.ax.tick_params(labelsize=11,length=2,pad=2)
        cb.set_label(label,fontsize=11,labelpad=2)
    fig.text(.045,.410,f'{len(xx):,} identical sparse GT pixels; no interpolation or residual-based removal. Color saturates at 80 m; statistics remain unclipped.',fontsize=11)
    total_points = summary['arms']['A']['geometry_pooled']['points']
    fig.text(.045,.387,f'Aggregate: 57 held-out RGB views; {total_points:,} measured-depth samples',fontsize=14,weight='bold')
    columns = ['Supervision','PSNR ↑ (dB)','SSIM ↑','LPIPS ↓','Depth MAE ↓ (m)','RMSE ↓ (m)','p95 ↓ (m)']
    rows = []
    numerical = {}
    for arm,label in [('A','A: RGB only'),('B','B: RGB + 0.01 depth')]:
        values = summary['arms'][arm]
        im,g = values['image_macro'],values['geometry_pooled']
        numbers = [im['psnr_db'],im['ssim'],im['lpips'],g['mae_m'],g['rmse_m'],g['p95_abs_m']]
        numerical[arm] = numbers
        rows.append([label]+[f'{v:.4f}' if i in [1,2] else f'{v:.3f}' for i,v in enumerate(numbers)])
    delta = np.asarray(numerical['B'])-np.asarray(numerical['A'])
    rows.append(['B − A']+[f'{v:+.4f}' if i in [1,2] else f'{v:+.3f}' for i,v in enumerate(delta)])
    table_ax = fig.add_axes([.045,.284,.91,.087])
    table_ax.set_axis_off()
    table = table_ax.table(cellText=rows,colLabels=columns,cellLoc='center',bbox=[0,0,1,1],colWidths=[.19]+[.135]*6)
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#d6dde5')
        cell.set_linewidth(.6)
        if row==0:
            cell.set_facecolor('#edf1f6')
            cell.set_text_props(weight='bold')
        elif col==0:
            cell.set_text_props(color={1:BLUE,2:ORANGE,3:INK}[row],weight='bold')
        if row==2 and col>=4:
            cell.set_facecolor('#e9f4ed')
    improvement = -100*delta[3]/numerical['A'][3]
    fig.text(.045,.265,f'Depth MAE: −{improvement:.1f}% with supervision. RGB trade-off: ΔPSNR {delta[0]:+.3f} dB, ΔSSIM {delta[1]:+.4f}, ΔLPIPS {delta[2]:+.4f}.',fontsize=12,weight='bold')
    fig.text(.045,.241,'(b) Platform capability: coupled ego / native-vehicle position swap',fontsize=16,weight='bold')
    image_axes(xs[0],.035,'Before scripted edit',views['original'],height=.168)
    image_axes(xs[1],.035,'After ego / existing-car swap',views['swapped'],height=.168)
    ax = fig.add_axes([xs[2],.035,.27,.168])
    ax.set_axis_off()
    ax.text(0,.99,'Extension layer over HUGSIM',fontsize=14,weight='bold',va='top')
    steps = ['Typed JSON scene orchestration','Decoupled ego + actor edit','Versioned previews + reset checks']
    for y,label in zip([.74,.52,.30],steps):
        patch = FancyBboxPatch((0,y),.99,.14,boxstyle='round,pad=.008,rounding_size=.025',facecolor='#f0f4f8',edgecolor='#b4c2d2',linewidth=.8)
        ax.add_patch(patch)
        ax.text(.495,y+.07,label,ha='center',va='center',fontsize=11.5)
    for y in [.705,.485]:
        ax.annotate('',xy=(.5,y-.04),xytext=(.5,y),arrowprops=dict(arrowstyle='->',lw=1,color='#5c7188'))
    ax.text(0,.22,f'Preview: {edit_report["frames"]} frames × 3 cameras; restoration verified',fontsize=10.7,va='top')
    ax.text(0,.13,f'JSON API: {api["cpu_tests_passed"]} CPU tests (not GPU end-to-end evidence)',fontsize=10.3,va='top')
    ax.text(0,.06,'HUGSIM already supports editing; this is\nplatform orchestration, not a quality ranking.',fontsize=10.5,va='top',color='#546172')
    fig.text(.045,.021,f'(b) Separate pretrained scene preview, frame {args.edit_frame}/front camera; no training or closed-loop execution. Not the A/B model.',fontsize=10.5,color='#546172')
    fig.text(.045,.006,'Boundary: same-scene, under-trained static SH control; no converged-quality, full-platform or HUGSIM head-to-head performance claim.',fontsize=10.5,color='#546172')
    name = 'exp1_scene551_supervision_and_editing'
    # Reject accidental text collisions, rather than relying only on inspection.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    drawn_texts = list(fig.texts)
    for axis in fig.axes:
        drawn_texts += list(axis.texts)+[axis.title,axis._left_title,axis._right_title]
        # axis-off image panels retain latent tick objects that are not drawn.
        if axis.axison:
            drawn_texts += axis.get_xticklabels()+axis.get_yticklabels()+[axis.xaxis.label,axis.yaxis.label]
        for tab in axis.tables:
            drawn_texts += [cell.get_text() for cell in tab.get_celld().values()]
    boxes = [(text,text.get_window_extent(renderer)) for text in dict.fromkeys(drawn_texts)
             if text.get_visible() and text.get_text().strip()]
    collisions = []
    for i,(a,aa) in enumerate(boxes):
        for b,bb in boxes[i+1:]:
            intersection = matplotlib.transforms.Bbox.intersection(aa,bb)
            if intersection is not None and intersection.width>1 and intersection.height>1:
                collisions.append([a.get_text(),b.get_text()])
    if collisions:
        raise ValueError('Text overlap: '+repr(collisions))
    outputs = []
    for extension in ['png','pdf','svg']:
        target = out/f'{name}.{extension}'
        fig.savefig(target,dpi=args.dpi,facecolor='white',metadata={'Creator':'plot_exp1_figure.py'} if extension=='pdf' else None)
        outputs.append(target)
    plt.close(fig)
    caption = (
        'Controllable offline LiDAR supervision and platform editing capabilities on Waymo scene 551. '
        '(a) Arm A uses RGB L1/SSIM only, with its LiDAR constructor blocked during training; '
        'Arm B adds 0.01 times the native L1 DepthLoss using real recorded LiDAR. '
        'Both start from the same fresh random static-SH checkpoint without old scene-training history, '
        'receive 300 identical scheduled updates, and are separately reloaded and rendered on 57 fixed held-out views. '
        f'The displayed frame is {args.frame}, camera {args.camera}, chosen before inspecting gains. '
        'Colors show sparse measured camera-Z and absolute residuals on identical reference support, not dense predicted depth; '
        'background pixels are unscored and no spatial interpolation or residual-based pruning is applied. '
        'The depth color scale saturates at 80 m; numerical statistics include all original residuals. '
        f'RGB metrics are image-wise macro averages; geometry statistics pool {total_points:,} fixed reference pixels. '
        f'Depth MAE decreases by {improvement:.1f}%, with small mixed RGB changes, not evidence of converged image fidelity. '
        'Both RGB renders remain close to constant-color images under this deliberately short random-initialization run. '
        '(b) An independent, already existing pretrained scene preview shows ego/existing-vehicle position exchange '
        'and a new ego view, with 61-frame/three-camera execution and restoration receipts. '
        'The diagram denotes the additional platform orchestration layer and CPU-tested API; '
        'it is not a matched native-HUGSIM baseline, a closed-loop driving result, or a novel-view repair quality benchmark. '
        'Online point-cloud export and driving-model inputs are disabled in (a).'
    )
    (out/'CAPTION.txt').write_text(caption+'\n')
    manifest = dict(script=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        sample_selection=dict(ab_frame=args.frame,ab_camera=args.camera,edit_frame=args.edit_frame,
            policy='Fixed existing example (10/front) and separate edit example (6/front); no ranking by B gains'),
        inputs=[dict(path=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),sha256=sha(p)) for p in sorted(files)],
        outputs=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in outputs],
        geometry_recomputed_from_saved_residuals=True,depth_mae_reduction_percent=improvement,text_overlap_check_passed=True,
        training_or_inference_executed=False,source_artifacts_modified=False,
        note='Panel B uses a different pretrained renderer and is not quantitatively compared to Panel A; physical radar was not used.')
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest['outputs'],indent=2))


if __name__=='__main__':
    main()

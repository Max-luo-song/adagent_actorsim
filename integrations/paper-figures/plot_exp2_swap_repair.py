"""Exp2 figure from archived TranslationSwap / ROI / DiFix artifacts only.

No teacher inference, rendering or training is executed. The DiFix target is
explicitly distinct from the distilled scene render and from real ground truth.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
P26 = ROOT/'outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase26'
DEFAULT = P26/'novel_swap_distillation_v1/scene551_ego_native3'
INK,BLUE,GREEN,GOLD = '#213040','#2166ac','#146b4b','#d99a00'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate(root,sample):
    sources = set()
    def load(path):
        sources.add(path)
        return read(path)
    render = load(root/'render/manifest.json')
    pseudo = load(root/'pseudo_gt/manifest.json')
    train = load(root/'structure/train/receipt.json')
    report = load(root/'structure/evaluation/report.json')
    for doc in [render,pseudo,train,report]:
        if not doc['completed'] or not doc['gpu_executed']:
            raise ValueError('Incomplete or non-GPU source artifact')
    if not pseudo['teacher_weights_verified'] or pseudo['identity_fallback'] or pseudo['pseudo_gt_is_truth']:
        raise ValueError('Requires actual frozen DiFix pseudo-targets, not an identity fallback or real-GT claim')
    allowed = {'models.Background._features_dc','models.Background._features_rest',
               'models.RoadNodes._features_dc','models.RoadNodes._features_rest'}
    if not set(train['changed_weights'])<=allowed or not train['geometry_and_actors_unchanged'] or report['geometry_changed']:
        raise ValueError('Not a geometry/actor-frozen color-only distillation')
    if report['checkpoint']!=train['checkpoint']:
        raise ValueError('Train/evaluation checkpoint differs')
    if sha(train['checkpoint']['path'])!=train['checkpoint']['sha256']:
        raise ValueError('Distilled checkpoint hash mismatch')
    rows = {r['id']:r for r in render['rows']}
    targets = {r['id']:r for r in pseudo['rows']}
    row = rows[sample]
    target = targets[sample]
    if row['kind']!='novel' or row['split']!='eval' or sample in train['trained_sample_ids']:
        raise ValueError('Select an actual held-out edited view')
    if row['edit_revision']!=1 or row['scene_variant']!='position_swapped' or not row['reference_sanitized']:
        raise ValueError('Not an edit-aware TranslationSwap row')
    if row['edit_program_sha256']!=render['edit_program']['sha256'] or target['edit_program_sha256']!=row['edit_program_sha256']:
        raise ValueError('Mismatched edit program')
    if not target['accepted'] or target['target_kind']!='difix_pseudo_gt':
        raise ValueError('Teacher target missing or rejected')
    raw_reference = rows[sample.replace('_novel','_original')]['reference']
    arrays = {}
    for name,record in [('before',row['before']),('reference',row['reference']),('reference_mask',row['reference_mask']),
                        ('raw_reference',raw_reference),('teacher',target['target']),('valid_mask',target['valid_mask'])]:
        # Resolve inside the chosen local artifact directory, avoiding stale
        # machine prefixes in historical manifest paths.
        old = Path(record['path'])
        stage = 'pseudo_gt' if name in ['teacher','valid_mask'] else 'render'
        path = root/stage/old.name
        if sha(path)!=record['sha256']:
            raise ValueError('Artifact differs from manifest: '+str(path))
        sources.add(path)
        arrays[name] = np.asarray(Image.open(path).convert('L' if 'mask' in name else 'RGB'))
    after = root/'structure/evaluation'/f'{sample}_after.png'
    arrays['after'] = np.asarray(Image.open(after).convert('RGB'))
    sources.add(after)
    shape = arrays['before'].shape
    if any(arrays[k].shape!=shape for k in ['teacher','after','raw_reference','reference']):
        raise ValueError('Image shapes differ')
    roi = arrays['reference_mask']==0
    if not roi.any():
        raise ValueError('Chosen view has an empty reference ROI')
    if not np.all(arrays['reference'][roi]==128) or not np.array_equal(arrays['reference'][~roi],arrays['raw_reference'][~roi]):
        raise ValueError('Reference neutralization does not match saved ROI')
    selected = [m for m in report['metrics'] if m['kind']=='novel']
    if len(selected)!=36:
        raise ValueError('Expected all 36 held-out edited views')
    for when in ['before','after']:
        for metric in ['l1','ssim_loss','edge_l1','psnr']:
            value = float(np.mean([m[when][metric] for m in selected]))
            if not np.isclose(value,report['averages']['novel'][when][metric],atol=1e-10):
                raise ValueError('Reported aggregate differs from per-view records')
    y,x = np.where(roi)
    roi_box = [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
    return arrays,row,train,report,roi_box,sources


def text_check(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += list(ax.texts)+[ax.title,ax._left_title,ax._right_title]
        if ax.axison:
            texts += ax.get_xticklabels()+ax.get_yticklabels()+[ax.xaxis.label,ax.yaxis.label]
        for table in ax.tables:
            texts += [c.get_text() for c in table.get_celld().values()]
    pairs = [(t,t.get_window_extent(renderer)) for t in dict.fromkeys(texts) if t.get_visible() and t.get_text().strip()]
    for i,(a,aa) in enumerate(pairs):
        for b,bb in pairs[i+1:]:
            intersection = matplotlib.transforms.Bbox.intersection(aa,bb)
            if intersection is not None and intersection.width>1 and intersection.height>1:
                raise ValueError('Text overlap: '+repr([a.get_text(),b.get_text()]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=DEFAULT)
    p.add_argument('--sample',default='0034_1_novel',help='First held-out left-front sample with nonempty reference ROI; not chosen by score')
    p.add_argument('--crop',type=int,nargs=4,default=[120,350,620,590],metavar=('X0','Y0','X1','Y1'))
    p.add_argument('--output',type=Path,default=ROOT/'outputs/paper_figures/exp2_swap_repair_v1')
    p.add_argument('--dpi',type=int,default=400)
    a = p.parse_args()
    root,out = a.run.resolve(),a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    images,row,train,report,roi_box,files = validate(root,a.sample)
    x0,y0,x1,y1 = a.crop
    h,w = images['before'].shape[:2]
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):
        raise ValueError('Invalid crop')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':INK,
        'axes.titlesize':14,'axes.titleweight':'bold','axes.titlepad':8,
        'pdf.fonttype':42,'svg.fonttype':'none'})
    fig = plt.figure(figsize=(14.4,14.0),facecolor='white')
    fig.text(.045,.982,'Exp 2: New-view repair after TranslationSwap',fontsize=21,weight='bold',va='top')
    fig.text(.045,.948,f'Waymo scene 551  |  held-out frame {row["source_frame"]}, left-front camera  |  archived GPU artifacts',fontsize=13,color='#536477')
    fig.text(.045,.919,'(a) Same edited camera: no repair / frozen teacher / distilled scene',fontsize=16,weight='bold')
    xs = [.045,.365,.685]
    def show(x,y,height,image,title,color=INK):
        ax = fig.add_axes([x,y,.27,height])
        ax.imshow(image,cmap='gray' if image.ndim==2 else None,vmin=0 if image.ndim==2 else None,vmax=255 if image.ndim==2 else None,interpolation='nearest')
        ax.set_axis_off()
        ax.set_title(title,color=color)
        return ax
    names = [('before','w/o repair',BLUE),('teacher','Frozen DiFix pseudo-GT',INK),('after','Ours: distilled scene render',GREEN)]
    for i,(key,label,color) in enumerate(names):
        ax = show(xs[i],.711,.184,images[key],label,color)
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,edgecolor=GOLD,facecolor='none',linewidth=1.6))
        zoom = show(xs[i],.551,.132,images[key][y0:y1,x0:x1],'',color)
        zoom.add_patch(Rectangle((0,0),1,1,transform=zoom.transAxes,clip_on=False,
                                edgecolor=GOLD,facecolor='none',linewidth=1.2))
    fig.text(.5,.696,'Teacher output is a generated target, not the final renderer or real GT. Residual artifacts remain in the distilled scene.',ha='center',fontsize=11.6,color='#86531e')
    fig.text(.045,.525,'(b) Reference conditioning: saved old-actor ROI neutralization',fontsize=16,weight='bold')
    for i,(key,label) in enumerate([('raw_reference','Original-pose RGB reference'),('reference_mask','Saved mask: black = suppressed'),('reference','ROI-neutralized reference')]):
        ax = show(xs[i],.310,.184,images[key],label)
        if key!='reference_mask':
            rx0,ry0,rx1,ry1 = roi_box
            ax.add_patch(Rectangle((rx0,ry0),rx1-rx0,ry1-ry0,edgecolor='#ba2564',facecolor='none',linewidth=1.6))
    rejected = int((images['reference_mask']==0).sum())
    fig.text(.045,.292,f'{rejected:,} reference pixels neutralized to RGB 128 ({100*rejected/(h*w):.2f}%). Reference pose differs from (a); do not compare those pixels as aligned views.',fontsize=11.2)
    fig.text(.045,.271,'(c) All 36 edited held-out views: agreement with DiFix pseudo-GT on saved static-valid masks',fontsize=14,weight='bold')
    before,after = [report['averages']['novel'][when] for when in ['before','after']]
    columns = ['Variant','PSNR ↑ (dB)','L1 ↓','1 − SSIM ↓','Edge L1 ↓','LPIPS','FID']
    rows = []
    for name,stats in [('w/o repair',before),('Ours: distilled scene',after)]:
        rows.append([name,f'{stats["psnr"]:.3f}',f'{stats["l1"]:.5f}',f'{stats["ssim_loss"]:.5f}',f'{stats["edge_l1"]:.5f}','not logged','not logged'])
    rows.append(['DiFix w/o ROI ablation','not available','—','—','—','—','—'])
    ax = fig.add_axes([.045,.161,.91,.091])
    ax.set_axis_off()
    table = ax.table(cellText=rows,colLabels=columns,cellLoc='center',colWidths=[.25]+[.125]*6,bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#d3dce6')
        cell.set_linewidth(.6)
        if r==0:
            cell.set_facecolor('#edf2f7')
            cell.set_text_props(weight='bold')
        if c==0 and r in [1,2]:
            cell.set_text_props(color=BLUE if r==1 else GREEN,weight='bold')
    l1_gain = 100*report['novel_l1_gain_fraction']
    edge_gain = 100*report['novel_edge_gain_fraction']
    fig.text(.045,.140,f'Pseudo-target agreement: ΔPSNR {after["psnr"]-before["psnr"]:+.3f} dB; L1 −{l1_gain:.2f}%; edge L1 −{edge_gain:.2f}%.',fontsize=12,weight='bold')
    fig.text(.045,.118,'Quality screen: NOT PASSED (edge improvement below 2%). This does not establish blind-region truth or complete artifact removal.',fontsize=11.7,color='#86531e')
    original = report['averages']['original']
    fig.text(.045,.096,f'Original-pose replay, real RGB GT (36 views): PSNR {original["before"]["psnr"]:.3f} → {original["after"]["psnr"]:.3f} dB. Different target from table (c).',fontsize=11.5)
    fig.text(.045,.068,f'{train["steps"]:,} offline student updates; only permitted Background / RoadNodes color features changed. Geometry and dynamic actors frozen.',fontsize=11.8)
    fig.text(.045,.043,'Frozen DiFix inference required no teacher retraining; ROI neutralization applies to the source-reference branch, not by painting the final rendering.',fontsize=11.3)
    fig.text(.045,.019,'No matched no-ROI ablation, LPIPS or FID in these records. Masked pseudo-GT agreement is not real novel-view reconstruction accuracy.',fontsize=11.3,color='#536477')
    text_check(fig)
    stem = 'exp2_translation_swap_roi_difix_distillation'
    outputs = []
    for ext in ['png','pdf']:
        path = out/f'{stem}.{ext}'
        fig.savefig(path,dpi=a.dpi,facecolor='white')
        outputs.append(path)
    plt.close(fig)
    caption = (
        'Exp 2: TranslationSwap new-view repair on Waymo scene 551. '
        f'(a) The same edited frame {row["source_frame"]}, camera {row["camera_id"]}, before repair, '
        'the frozen DiFix generated pseudo-target, and the independently evaluated color-distilled scene. '
        'Yellow rectangles and identical-coordinate crops expose remaining disocclusion/road artifacts. '
        '(b) The saved original-pose reference, actual binary reference mask, and ROI-neutralized reference. '
        'This conditioning branch uses a different camera pose from (a); its ROI is not a pixel-aligned repair of the final image. '
        '(c) All 36 held-out edited views are evaluated against DiFix pseudo-GT on their saved valid static masks. '
        f'The masked PSNR changes from {before["psnr"]:.3f} to {after["psnr"]:.3f} dB, '
        f'with L1 reduced {l1_gain:.2f}% and edge L1 reduced {edge_gain:.2f}%. '
        'Geometry and dynamic nodes were frozen throughout 1,224 student color-feature updates. '
        'Teacher images must not be interpreted as final renders or real observations. '
        'The renderer retains visible artifacts and the registered quality screen did not pass its 2% edge-improvement requirement. '
        'There is no matched no-ROI causal ablation or recorded LPIPS/FID; no fabricated entries are supplied. '
        'This is an offline mechanism/limitation figure, not evidence of complete ghost removal, physical geometry recovery, or closed-loop driving.'
    )
    (out/'CAPTION.txt').write_text(caption+'\n')
    with (out/'metrics.csv').open('w') as handle:
        writer = csv.DictWriter(handle,fieldnames=['variant','target','views','psnr_db','l1','one_minus_ssim','edge_l1','lpips','fid','status'])
        writer.writeheader()
        for label,stats in [('before',before),('distilled',after)]:
            writer.writerow(dict(variant=label,target='DiFix pseudo-GT, saved static-valid mask',views=36,
                psnr_db=stats['psnr'],l1=stats['l1'],one_minus_ssim=stats['ssim_loss'],edge_l1=stats['edge_l1'],
                lpips='',fid='',status='observed'))
        writer.writerow(dict(variant='DiFix_without_ROI_ablation',status='matched ablation not available'))
    inventory = []
    for directory in [DEFAULT,P26/'novel_far_car_distillation_v1/scene551_ego_native3_forward15m']:
        file = directory/'structure/evaluation/report.json'
        if file.exists():
            d = read(file)
            inventory.append(dict(run=str(directory.relative_to(ROOT)),report_sha256=sha(file),
                completed=d['completed'],quality_screen_passed=d['quality_screen_passed'],
                novel_averages=d['averages']['novel'],lpips_logged=False,fid_logged=False))
    (out/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    manifest = dict(script=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        run=str(root),sample=a.sample,selection='First held-out left-front view with nonempty reference ROI, not best-score selection',
        crop_xyxy=a.crop,reference_roi_xyxy=roi_box,reference_pixels_neutralized=rejected,
        teacher_is_pseudo_gt=True,student_is_independent_renderer_output=True,
        reference_pose_matches_edited_view=False,static_color_only_receipt_verified=True,
        quality_screen_passed=report['quality_screen_passed'],text_overlap_check_passed=True,
        inputs=[dict(path=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f),sha256=sha(f)) for f in sorted(files)],
        outputs=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in outputs],
        new_training_inference_or_rendering=False)
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest['outputs'],indent=2))


if __name__=='__main__':
    main()

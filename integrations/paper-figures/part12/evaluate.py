"""Measure fresh native pilot exports and regenerate publication panels."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity
import torch
from .geometry import directions
from .raw_lidar import ROOT,RUNS
from .prepare import load_protocols,key,write

PAPER=ROOT/'paper_assets_export/part1_2_reconstruction'

def csvfile(path,rows):
    if not rows:raise ValueError('No measured rows; refusing to replace tables')
    names=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rows)
    lines=['| '+' | '.join(names)+' |','| '+' | '.join(['---']*len(names))+' |']
    for r in rows:lines.append('| '+' | '.join('not available' if r.get(k) is None else str(r.get(k,'')) for k in names)+' |')
    path.with_suffix('.md').write_text('\n'.join(lines)+'\n')

def load_metric(device):
    spec=importlib.util.spec_from_file_location('parts12_metric',ROOT/'integrations/sensor-render-smoke/metrics.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    metric=mod.CheckpointLPIPS(ROOT/'outputs/exp1_radar_vs_image/scene551_real_ablation/clean_rgb_start_20261124_v4/lpips_metric_only.pth')
    return metric.model.to(device)

def image_metrics(gt,pred,metric,device):
    gt=np.asarray(gt,dtype=np.float32)/255.;pred=np.asarray(pred,dtype=np.float32)/255.
    if gt.shape!=pred.shape:raise ValueError('Image dimensions mismatch')
    mse=np.mean((gt-pred)**2)
    with torch.inference_mode():
        x=torch.from_numpy(pred.transpose(2,0,1).copy())[None].to(device);y=torch.from_numpy(gt.transpose(2,0,1).copy())[None].to(device)
        lp=float(metric(x,y,normalize=True).mean().item())
    return dict(psnr_db=float(-10*np.log10(max(mse,1e-20))),ssim=float(structural_similarity(gt,pred,data_range=1.,channel_axis=-1)),lpips=lp)

def images(protocol,item,metric,device):
    archives=json.loads((PAPER/'canonical_image_runs.json').read_text());ours=next(r for r in archives if r['dataset']==protocol['dataset'] and r['scene']==protocol['scene'])
    out=RUNS/'hugsim'/key(protocol);data=RUNS/'hugsim_data'/key(protocol);rows=[]
    metadata=json.loads((data/'meta_data.json').read_text());frames={(f['source_frame'],f['camera_id']):f for f in metadata['frames']}
    for ordinal,frame in enumerate(protocol['test_frames']):
        for cam in protocol['cameras']:
            native=Path(frames[(frame,cam)]['rgb_path']);gt=data/native
            baseline=out/'rerender_test'/(native.parent.name+'_'+native.stem+'.png')
            other=Path(ours['render_directory'])/f'{ordinal:06d}_{cam}.png'
            for method,path in [('HUGSIM (controlled shared-data SH baseline)',baseline),('ActorSim (archived 40k checkpoint)',other)]:
                if not path.is_file():raise FileNotFoundError(str(path))
                values=image_metrics(np.array(Image.open(gt).convert('RGB')),np.array(Image.open(path).convert('RGB')),metric,device)
                rows.append(dict(dataset=protocol['dataset'],scene=protocol['scene'],frame=frame,camera=cam,method=method,
                    gt=str(gt),prediction=str(path),protocol_sha256=item['sha256'],**values))
    write(out/'common_uint8_image_metrics.json',rows)
    grouped=[]
    for method in sorted({r['method'] for r in rows}):
        sub=[r for r in rows if r['method']==method]
        grouped.append(dict(dataset=protocol['dataset'],scene=protocol['scene'],method=method,n_test_views=len(sub),
            **{m:float(np.mean([r[m] for r in sub])) for m in ('psnr_db','ssim','lpips')},
            protocol='shared native resized/undistorted GT; uint8 PNG; full image; uniform7 SSIM; Alex LPIPS',
            source=str(out/'common_uint8_image_metrics.json')))
    return rows,grouped

def lasers(protocol):
    folder=RUNS/'lidar'/key(protocol);rows=[]
    for frame in protocol['test_frames']:
        gtpath=RUNS/'lidar_data'/key(protocol)/'frames'/f'{frame:06d}.npz';predpath=folder/'native_test_exports'/f'{frame:06d}.npz'
        gt=np.load(gtpath);pred=np.load(predpath);g=gt['range'];p=pred['range'];ph=(pred['hit_probability']>=.5)&np.isfinite(p)&(p>0)&(p<=80)
        if 'checkpoint_reloaded' not in pred or not bool(pred['checkpoint_reloaded']):raise ValueError('Independent native checkpoint rerender required')
        gh=gt['hit']&(g<=80);valid=gt['valid_ray']&(g<=80)
        if p.shape!=g.shape:raise ValueError('Native angular grid mismatch')
        errors=np.where(ph,p,0)[gh]-g[gh]
        ray=directions(gt['beam_inclinations'],g.shape[1]);points=(ray*p[...,None])[ph]
        if 'raw_xyz' in gt:
            target=gt['raw_xyz'];target=target[(np.linalg.norm(target,axis=1)>0)&(np.linalg.norm(target,axis=1)<=80)]
        else:target=(ray*g[...,None])[gh]
        if len(points) and len(target):
            d1=cKDTree(target).query(points,workers=2)[0];d2=cKDTree(points).query(target,workers=2)[0]
            cd=float((d1.mean()+d2.mean())/2);precision=float(np.mean(d1<=.1));recall=float(np.mean(d2<=.1));fscore=2*precision*recall/max(precision+recall,1e-20)
        else:cd=None;fscore=0.
        accuracy=float(np.mean(ph[valid]==gh[valid])) if bool(gt['ray_hit_observed']) else None
        rows.append(dict(dataset=protocol['dataset'],scene=protocol['scene'],frame=frame,
            chamfer_distance_m=cd,fscore_0_1m=fscore,range_rmse_m=float(np.sqrt(np.mean(errors**2))),
            medae_m=float(np.median(abs(errors))),mae_m=float(np.mean(abs(errors))),p95_m=float(np.percentile(abs(errors),95)),
            ray_drop_accuracy=accuracy,gt_points=len(target),rendered_points=len(points),gt=str(gtpath),prediction=str(predpath)))
    write(folder/'measured_metrics.json',rows)
    summary=dict(dataset=protocol['dataset'],scene=protocol['scene'],test_frames=len(rows),
        **{m:(float(np.mean([r[m] for r in rows if r[m] is not None])) if any(r[m] is not None for r in rows) else None)
           for m in ('chamfer_distance_m','fscore_0_1m','range_rmse_m','medae_m','mae_m','p95_m','ray_drop_accuracy')},
        protocol='<=80m; symmetric mean Euclidean CD; 0.1m F-score; range includes missed GT returns as zero prediction; frame macro mean',
        ray_drop_status='native observed full range grid' if protocol['dataset']=='Waymo' else 'unavailable: raw packets omit fired no-return rays',
        source=str(folder/'measured_metrics.json'))
    return rows,summary

def plots(image_rows,lidar_rows):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    scenes=list(dict.fromkeys((r['dataset'],r['scene']) for r in image_rows))
    fig,axes=plt.subplots(len(scenes)*2,3,figsize=(12,4.4*len(scenes)),gridspec_kw={'height_ratios':[3,1]*len(scenes)})
    selected=[]
    for s,(dataset,scene) in enumerate(scenes):
        front=[r for r in image_rows if r['dataset']==dataset and r['scene']==scene and r['camera']==0]
        candidates=[]
        for b in front:
            if not b['method'].startswith('HUGSIM'):continue
            o=next(r for r in front if r['frame']==b['frame'] and r['method'].startswith('ActorSim'))
            candidates.append((o['psnr_db']-b['psnr_db'],b,o))
        _,b,o=max(candidates,key=lambda x:x[0]);selected.append({'baseline':b,'ours':o})
        for c,(title,path) in enumerate([('Ground Truth',b['gt']),('HUGSIM (shared-data SH)',b['prediction']),('ActorSim',o['prediction'])]):
            im=np.array(Image.open(path).convert('RGB'));h,w=im.shape[:2];ax=axes[2*s,c];ax.imshow(im);ax.axis('off');ax.set_title(f'{dataset} {scene}, t={b["frame"]}\n{title}')
            crop=axes[2*s+1,c];crop.axis('off')
            for j,(x,y,cw,ch) in enumerate([(.25,.58,.24,.28),(.55,.34,.24,.28)]):
                ax.add_patch(Rectangle((x*w,y*h),cw*w,ch*h,fill=False,edgecolor=('#c62828','#1565c0')[j],linewidth=1.2))
                inset=crop.inset_axes([j*.51,0,.49,1]);inset.imshow(im[int(y*h):int((y+ch)*h),int(x*w):int((x+cw)*w)]);inset.axis('off')
    fig.tight_layout(pad=.6);fig.savefig(PAPER/'fig2_image_recon_comparison.png',dpi=300);fig.savefig(PAPER/'fig2_image_recon_comparison.pdf',dpi=300);plt.close(fig)
    write(PAPER/'fig2_fresh_pilot_provenance.json',selected)
    scenes=list(dict.fromkeys((r['dataset'],r['scene']) for r in lidar_rows));fig,axes=plt.subplots(3,2*len(scenes),figsize=(8*len(scenes),9))
    for si,(dataset,scene) in enumerate(scenes):
        row=next(r for r in lidar_rows if r['dataset']==dataset and r['scene']==scene and r['frame']==20)
        gt=np.load(row['gt']);pred=np.load(row['prediction']);ray=directions(gt['beam_inclinations'],gt['range'].shape[1])
        for ci,(title,dist,intensity,mask) in enumerate([('GT LiDAR',gt['range'],np.clip(gt['intensity'],0,1),gt['hit']),
                    ('Rendered LiDAR',pred['range'],pred['intensity'],pred['hit_probability']>=.5)]):
            valid=mask&(dist>0)&(dist<=80);xyz=(ray*dist[...,None])[valid]
            if ci==0 and 'raw_xyz' in gt:xyz=gt['raw_xyz'][np.linalg.norm(gt['raw_xyz'],axis=1)<=80]
            col=2*si+ci;ax=axes[0,col];ax.scatter(xyz[:,0],xyz[:,1],c=np.linalg.norm(xyz,axis=1),s=.15,cmap='turbo',vmin=0,vmax=80,rasterized=True)
            ax.set(xlim=(-40,40),ylim=(-40,40),aspect='equal',title=f'{dataset} {scene} / {title}',xlabel='x (m)',ylabel='y (m)')
            ax.add_patch(Rectangle((0,-8),15,16,fill=False,edgecolor='#c62828',lw=1))
            z=ax.inset_axes([.65,.65,.33,.33]);z.scatter(xyz[:,0],xyz[:,1],c=np.linalg.norm(xyz,axis=1),s=.4,cmap='turbo',vmin=0,vmax=80,rasterized=True);z.set(xlim=(0,15),ylim=(-8,8));z.set_xticks([]);z.set_yticks([])
            for rr,value,cmap,vmax,label in [(1,dist,'turbo',80,'Range (m)'),(2,intensity,'gray',1,'Intensity (normalized)')]:
                axes[rr,col].imshow(np.where(valid,value,np.nan),aspect='auto',cmap=cmap,vmin=0,vmax=vmax)
                axes[rr,col].set(title=label,xlabel='Calibrated azimuth column',ylabel='Beam row')
    fig.tight_layout(rect=(0,0,.94,1))
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    bar=fig.add_axes([.955,.40,.012,.50]);fig.colorbar(ScalarMappable(norm=Normalize(0,80),cmap='turbo'),cax=bar,label='Distance / range (m)')
    bar=fig.add_axes([.955,.08,.012,.20]);fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='gray'),cax=bar,label='Intensity (normalized)')
    fig.savefig(PAPER/'fig3_standalone_lidar_recon.png',dpi=300);fig.savefig(PAPER/'fig3_standalone_lidar_recon.pdf',dpi=300);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',action='append');p.add_argument('--device',default='cpu',choices=['cpu','cuda']);a=p.parse_args()
    selected=load_protocols(a.scene or ['621','scene-0000'])
    # Validate all required products before replacing any published table/figure.
    for _,protocol in selected:
        for f in [RUNS/'hugsim'/key(protocol)/'rerender_completed.json',RUNS/'lidar'/key(protocol)/'training_completed.json']:
            if not f.is_file():raise FileNotFoundError('No completed native run: '+str(f))
    metric=load_metric(a.device);image_rows=[];image_summary=[];lidar_rows=[];lidar_summary=[]
    for item,protocol in selected:
        rs,ss=images(protocol,item,metric,a.device);image_rows+=rs;image_summary+=ss
        rs,ss=lasers(protocol);lidar_rows+=rs;lidar_summary.append(ss)
    # Retain the other archived scenes as explicitly UNPAIRED/pending rows.
    # Never pool their float-render metrics with the freshly matched PNG cohort.
    measured={(r['dataset'],r['scene']) for r in image_summary}
    archives=json.loads((PAPER/'canonical_image_runs.json').read_text())
    for archived in archives:
        ds,sc=archived['dataset'],archived['scene']
        if (ds,sc) in measured:continue
        image_summary.append(dict(dataset=ds,scene=sc,method='ActorSim (archived, unpaired native report)',n_test_views=None,
            psnr_db=archived.get('psnr_db'),ssim=archived.get('ssim'),lpips=archived.get('lpips'),
            protocol='historical native float metrics; not newly paired/re-evaluated',source=archived['metric_file']))
        image_summary.append(dict(dataset=ds,scene=sc,method='HUGSIM (not trained/evaluated)',n_test_views=None,psnr_db=None,ssim=None,lpips=None,
            protocol='pending matched native training and rerender',source=''))
        lidar_summary.append(dict(dataset=ds,scene=sc,test_frames=None,chamfer_distance_m=None,fscore_0_1m=None,range_rmse_m=None,
            medae_m=None,mae_m=None,p95_m=None,ray_drop_accuracy=None,protocol='pending independent native LiDAR-GS training',source=''))
    csvfile(PAPER/'table1_image_recon_vs_hugsim.csv',image_summary);csvfile(PAPER/'table2_standalone_lidar_metrics.csv',lidar_summary)
    plots(image_rows,lidar_rows)
    write(PAPER/'fresh_pilot_evaluation.json',dict(image_rows=image_rows,lidar_rows=lidar_rows,baseline='controlled shared-data native SH, not original author preprocessing',
        ray_drop_nuscenes='not available',image_test_protocol='full-image uint8 re-evaluation of both methods'))

if __name__=='__main__':main()

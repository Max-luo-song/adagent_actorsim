"""CPU-only deterministic mining and Fig.12-style layout of archived renders.

No rendering/training/image repair. Complete three-arm held-out views only.
References are frozen DiFix pseudo-targets, never real novel-view ground truth.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import sobel

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/paper_ablation_suite/exp2_multiscene_v1'
OLD=ROOT/'outputs/paper_ablation_suite/exp2_no_roi_ready'
SWAP=ROOT/'outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase26/novel_swap_distillation_v1/scene551_ego_native3'
VARIANTS=['before','no_roi','ours']
LABELS=['HUGSIM-style','Ours (w/o ROI)','Ours']

def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def image(path,mask=False):return np.array(Image.open(path).convert('L' if mask else 'RGB'))
def csv_write(path,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def discover(out):
    summary=read(BASE/'multiscene_summary.json');cases=[];inventory=[]
    for scene in [551,552,621,31]:
        root=SWAP if scene==551 else BASE/f'scene{scene}'
        if scene==551:
            targets={r['id']:r for r in read(root/'pseudo_gt/manifest.json')['rows']}
            metrics=read(OLD/'metrics_all.json')
            records={v:{r['id']:r for r in metrics['per_view'][v]} for v in VARIANTS}
            metadata={r['id']:r for r in read(OLD/'rows.json')}
        else:
            targets={r['id']:r for r in read(root/'ours/pseudo_gt/manifest.json')['rows']}
            metadata={r['id']:r for r in read(root/'render/rows.json')}
        admitted=0;front=0
        for key,row in targets.items():
            if row['split']!='eval' or row['kind']!='novel':continue
            frame=row['source_frame'];camera=row['camera_id']
            paths=({v:records[v][key]['image']['path'] for v in VARIANTS} if scene==551 else
                dict(before=str(root/'render'/f'{key}_before.png'),no_roi=str(root/'no_roi/evaluation'/f'{key}_after.png'),ours=str(root/'ours/evaluation'/f'{key}_after.png')))
            target=row['target']['path'] if scene==551 else row['target_path']
            valid=row['valid_mask']['path'] if scene==551 else row['valid_mask_path']
            refmask=metadata[key]['reference_mask']['path'] if scene==551 else row['reference_mask_path']
            if not all(Path(p).is_file() for p in [*paths.values(),target,valid,refmask]):continue
            sizes={Image.open(p).size for p in [*paths.values(),target,valid,refmask]}
            if len(sizes)!=1:raise ValueError('Nonaligned image dimensions: '+key)
            admitted+=1
            if camera!=0:continue
            front+=1
            cases.append(dict(scene=scene,id=key,frame=frame,camera_id=camera,camera='CAM_FRONT',split='eval',
                paths=paths,target=target,valid_mask=valid,reference_mask=refmask,source_manifest=str(root/'pseudo_gt/manifest.json' if scene==551 else root/'ours/pseudo_gt/manifest.json')))
        inventory.append(dict(scene=scene,complete_eval_views=admitted,front_candidates=front,three_arms=True,summary_source=str(BASE/'multiscene_summary.json')))
    for scene in [23,172]:
        root=BASE/f'scene{scene}';inventory.append(dict(scene=scene,admitted=False,reason='not present in completed four-scene aggregate; excluded from quantitative/qualitative pairing',directory_exists=root.exists()))
    phase=SWAP.parents[1]
    other=[]
    for p in sorted(phase.iterdir()):
        if p.is_dir() and p.name.startswith(('novel_','novel-','difix')):other.append(str(p))
    write(out/'asset_inventory.json',dict(completed=inventory,other_named_distillation_roots=other,
        discovered_front_triplets=len(cases),total_complete_views=sum(r.get('complete_eval_views',0) for r in inventory),
        reference='common ROI-neutralized DiFix pseudo-target; not measured novel-view truth',
        baseline_identity='unrepaired in-project framework renderer; NOT independently trained original HUGSIM',
        no_gpu_needed=True))
    return cases,summary

def basic(a,b,mask):
    x=a.astype(np.float64)/255.;y=b.astype(np.float64)/255.;n=int(mask.sum())
    if n<64:return None
    d=x-y;mse=float(np.mean(d[mask]**2))
    mx=mask[:,1:]&mask[:,:-1];my=mask[1:]&mask[:-1]
    edge=(np.abs(np.diff(d,axis=1))[mx].sum()+np.abs(np.diff(d,axis=0))[my].sum())/(3*max(1,int(mx.sum()+my.sum())))
    return dict(psnr=float(-10*np.log10(max(mse,1e-12))),l1=float(np.abs(d[mask]).mean()),edge_l1=float(edge),valid_pixels=n)

def choose_crop(arrays,target,valid):
    """Outcome-based qualitative mining, fixed search grid; not a test estimator.

    Pick one current-view near-field window using raw-vs-teacher discrepancy and
    repair gains. It is NOT the differently posed teacher-reference ROI.
    """
    h,w=valid.shape;cw=int(w*.34);ch=int(h*.32);choices=[]
    for y in np.linspace(.36*h,.93*h-ch,6).astype(int):
        for x in np.linspace(0,w-cw,8).astype(int):
            box=[int(x),int(y),int(x+cw),int(y+ch)];mask=valid[y:y+ch,x:x+cw]
            if mask.mean()<.35:continue
            stats={v:basic(a[y:y+ch,x:x+cw],target[y:y+ch,x:x+cw],mask) for v,a in arrays.items()}
            if any(s is None for s in stats.values()):continue
            delta=stats['ours']['psnr']-stats['before']['psnr'];extra=stats['ours']['psnr']-stats['no_roi']['psnr']
            score=.65*delta+.35*extra+.12*min(stats['before']['l1']/.05,2)
            choices.append((score,box,stats))
    if not choices:raise ValueError('No valid near-field detail window')
    return max(choices,key=lambda x:(x[0],-x[1][1],-x[1][0]))[1:]

def evaluate(out,cases,threads):
    import torch
    torch.set_num_threads(threads)
    metrics=module('strict_saved_lpips',ROOT/'integrations/sensor-render-smoke/metrics.py')
    plan=read(OLD/'plan.json');weights=plan['lpips_weights']
    if sha(weights['path'])!=weights['sha256']:raise ValueError('LPIPS frozen weights changed')
    lpips=metrics.CheckpointLPIPS(weights['path'])
    write(out/'lpips_provenance.json',lpips.provenance)
    policy=module('fixed_color_loss',ROOT/'integrations/novel-view-distillation/quality_v2/quality_policy.py')
    cache=out/'per_frame';cache.mkdir(exist_ok=True)
    records=[]
    for i,case in enumerate(cases):
        saved=cache/f's{case["scene"]}_{case["id"]}.json'
        pins={str(p):sha(p) for p in [*case['paths'].values(),case['target'],case['valid_mask'],case['reference_mask']]}
        if saved.exists() and read(saved).get('source_hashes')==pins:
            records.append(read(saved));continue
        arrays={v:image(p) for v,p in case['paths'].items()};target=image(case['target']);valid=image(case['valid_mask'],True)>0
        box,local=choose_crop(arrays,target,valid);x0,y0,x1,y1=box
        cropmask=valid[y0:y1,x0:x1];crop_target=target[y0:y1,x0:x1]
        stats={}
        for v,a in arrays.items():
            c=a[y0:y1,x0:x1];s=basic(a,target,valid)
            with torch.inference_mode():
                terms=policy.loss_terms(torch.tensor(c/255.,dtype=torch.float32),torch.tensor(crop_target/255.,dtype=torch.float32),torch.tensor(cropmask))
            full=dict(s,lpips_full=lpips.compute(a.astype(np.float32)/255,target.astype(np.float32)/255))
            detail=dict(local[v],one_minus_ssim=2*float(terms['ssim']),lpips_crop=lpips.compute(c.astype(np.float32)/255,crop_target.astype(np.float32)/255))
            stats[v]=dict(full_static=full,current_view_detail=detail)
        g=np.dot(arrays['before'].astype(float)/255,[.299,.587,.114]);lower=g[int(g.shape[0]*.45):]
        gradient=np.hypot(sobel(lower,0)/8,sobel(lower,1)/8)
        rgb=arrays['before'][int(g.shape[0]*.45):].astype(float)/255
        marks=((rgb.min(-1)>.55)&(rgb.max(-1)-rgb.min(-1)<.16))|((rgb[:,:,0]>.5)&(rgb[:,:,1]>.4)&(rgb[:,:,2]<.35))
        content=float(.6*np.mean(gradient>.06)+.4*np.mean(marks))
        before,no_roi,ours=[stats[v]['current_view_detail'] for v in VARIANTS]
        record=dict(**case,crop_xyxy=box,stats=stats,source_hashes=pins,detail_kind='metric-selected current-view near-field window; not the teacher-reference ROI',
            delta_psnr_raw=ours['psnr']-before['psnr'],delta_psnr_no_roi=ours['psnr']-no_roi['psnr'],
            delta_edge_l1_raw=before['edge_l1']-ours['edge_l1'],delta_lpips_raw=before['lpips_crop']-ours['lpips_crop'],
            delta_lpips_no_roi=no_roi['lpips_crop']-ours['lpips_crop'],
            relative_edge_reduction=(before['edge_l1']-ours['edge_l1'])/max(before['edge_l1'],1e-10),content_score=content,
            reference_neutralized_fraction=float(np.mean(image(case['reference_mask'],True)==0)),
            image_mean_luminance=float(g.mean()),reference_kind='DiFix pseudo-target; agreement, not real-GT accuracy')
        write(saved,record);records.append(record)
        print(f'{i+1}/{len(cases)} scene={case["scene"]} frame={case["frame"]} detail ΔPSNR={record["delta_psnr_raw"]:.3f} dB / extra={record["delta_psnr_no_roi"]:.3f}',flush=True)
    return records

def rank(records):
    weights=dict(delta_psnr_raw=.35,delta_psnr_no_roi=.20,relative_edge_reduction=.15,delta_lpips_raw=.10,delta_lpips_no_roi=.10,content_score=.10)
    for r in records:r['score']=0.
    for key,weight in weights.items():
        values=np.array([r[key] for r in records]);order=np.argsort(np.argsort(values,kind='stable'),kind='stable')/max(1,len(values)-1)
        for r,q in zip(records,order):r['score']+=weight*float(q)
    ordered=sorted(records,key=lambda r:(-r['score'],r['scene'],r['frame']))
    by_scene={s:[r for r in ordered if r['scene']==s] for s in sorted({r['scene'] for r in ordered})}
    best_scenes=sorted(by_scene,key=lambda s:-by_scene[s][0]['score'])[:3]
    selected=[]
    for s in best_scenes:
        first=by_scene[s][0];second=next((r for r in by_scene[s][1:] if abs(r['frame']-first['frame'])>=10),by_scene[s][1])
        selected.extend([first,second])
    selected.sort(key=lambda r:-r['score'])
    # Complementary columns: strongest incremental ROI effect vs strongest
    # road/content-weighted repair from a different scene, among the Top-6 only.
    right=max(selected,key=lambda r:r['delta_psnr_no_roi']+.3*max(r['delta_lpips_no_roi'],0)+.05*r['reference_neutralized_fraction'])
    left=max((r for r in selected if r['scene']!=right['scene']),key=lambda r:r['score']+.2*r['content_score'])
    return ordered,selected,[left,right],weights

def figures(out,selected,pair):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig=plt.figure(figsize=(14,23),facecolor='white')
    left=.012;gap=.012;pw=(.98-2*gap)/3;ph=pw*(14/23)*(2/3);pitch=.158
    for col,label in enumerate(LABELS):fig.text(left+col*(pw+gap)+pw/2,.992,label,ha='center',va='top',fontsize=14)
    for row,r in enumerate(selected):
        top=.965-row*pitch
        for col,v in enumerate(VARIANTS):
            ax=fig.add_axes([left+col*(pw+gap),top-.018-ph,pw,ph]);ax.imshow(image(r['paths'][v]));ax.axis('off');x0,y0,x1,y1=r['crop_xyxy']
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#d62828',lw=.85,linestyle='--'))
        title=f'#{row+1}  Scene {r["scene"]}, frame {r["frame"]}, CAM_FRONT | detail ΔPSNR {r["delta_psnr_raw"]:+.2f} dB; extra ROI {r["delta_psnr_no_roi"]:+.2f} dB; ΔLPIPS {r["delta_lpips_raw"]:+.4f}'
        fig.text(left,top,title,fontsize=10,va='top')
    fig.savefig(out/'candidates_contact_sheet.png',dpi=220);plt.close(fig)
    # Exact requested compact 3x2 layout; preserve each image's aspect ratio.
    h,w=image(pair[0]['paths']['before']).shape[:2]
    fig,axes=plt.subplots(3,2,figsize=(12,12*1.5*h/w),gridspec_kw=dict(wspace=.02,hspace=.03))
    fig.subplots_adjust(left=.078,right=.996,top=.965,bottom=.01,wspace=.02,hspace=.03)
    for col,r in enumerate(pair):
        for row,v in enumerate(VARIANTS):
            ax=axes[row,col];a=image(r['paths'][v]);ax.imshow(a,interpolation='nearest');ax.set_axis_off()
            x0,y0,x1,y1=r['crop_xyxy'];ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#d62828',lw=.8,linestyle=(0,(4,3))))
            # Exact-pixel crop, nearest interpolation. Inset lies in upper-right
            # sky area and uses the same scale/location in all method rows.
            zoom=ax.inset_axes([.61,.68,.37,.30]);zoom.imshow(a[y0:y1,x0:x1],interpolation='nearest');zoom.set_xticks([]);zoom.set_yticks([])
            for spine in zoom.spines.values():spine.set_edgecolor('#d62828');spine.set_linewidth(.7)
            if row==0:ax.set_title(f'Waymo {r["scene"]} · frame {r["frame"]}',fontsize=11,pad=5)
    for row,label in enumerate(LABELS):
        pos=axes[row,0].get_position();fig.text(.032,(pos.y0+pos.y1)/2,label,rotation=90,ha='center',va='center',fontsize=17,fontfamily='DejaVu Serif')
    for extension in ['png','pdf']:fig.savefig(out/f'fig4_2_difix_comparison.{extension}',dpi=300)
    plt.close(fig)

def tables(out,summary):
    entries=[]
    for scene,data in summary['per_scene'].items():
        for regime,branches in data['regimes'].items():
            for variant,s in branches.items():entries.append(dict(scene=scene,regime=regime,variant=variant,**s,
                source=str(BASE/'multiscene_summary.json'),source_key=f'per_scene.{scene}.regimes.{regime}.{variant}',
                reference='common Ours DiFix pseudo-target',lpips_scope='archived regime definition; not interchangeable with newly mined detail-window LPIPS'))
        for variant,fid in data['fid_36'].items():entries.append(dict(scene=scene,regime='full_rgb_distribution',variant=variant,n_views=36,FID_36=fid,
            source=str(BASE/'multiscene_summary.json'),source_key=f'per_scene.{scene}.fid_36.{variant}',reference='DiFix pseudo-target distribution; small-sample FID'))
    for variant,value in summary['pooled_fid'].items():entries.append(dict(scene='pooled_4_scenes',regime='full_rgb_distribution',variant=variant,n_views=144,FID_144=value,source=str(BASE/'multiscene_summary.json'),source_key=f'pooled_fid.{variant}'))
    csv_write(out/'table4_3_all_scenes.csv',entries)
    aggregate=[]
    for regime in ['full_static','ref_roi_box','neutral_active_roi']:
        for v in VARIANTS:
            scene_stats=[data['regimes'][regime][v] for data in summary['per_scene'].values()]
            n=sum(s['n_views'] for s in scene_stats)
            metrics={k:sum(s[k]*s['n_views'] for s in scene_stats)/n for k in ['psnr','l1','one_minus_ssim','edge_l1','lpips']}
            aggregate.append(dict(regime=regime,variant=v,n_views=n,**metrics))
    csv_write(out/'table4_3_pooled_views.csv',aggregate)
    macro=[]
    for regime in ['full_static','ref_roi_box','neutral_active_roi']:
        for variant in VARIANTS:
            stats=[v['regimes'][regime][variant] for v in summary['per_scene'].values()]
            row=dict(regime=regime,variant=variant,n_scenes=len(stats),std_definition='population std across four scene means, ddof=0; not per-view std')
            for metric in ['psnr','l1','one_minus_ssim','edge_l1','lpips']:
                values=[s[metric] for s in stats];row[metric+'_scene_mean']=float(np.mean(values));row[metric+'_scene_std']=float(np.std(values))
            macro.append(row)
    csv_write(out/'table4_3_scene_mean_std.csv',macro)
    return aggregate

def narrative(out,selected,pair,aggregate,summary):
    rows='| 区域 / 有效视图 | 方法 | PSNR ↑ | 1−SSIM ↓ | Edge-L1 ↓ | LPIPS ↓ |\n|---|---|---:|---:|---:|---:|\n'
    names=dict(before='未修补渲染',no_roi='w/o ROI',ours='Ours')
    regions=dict(full_static='全图静态有效区',ref_roi_box='归档参考ROI坐标框',neutral_active_roi='归档活跃足迹区')
    for r in aggregate:rows+=f'| {regions[r["regime"]]} / {r["n_views"]} | {names[r["variant"]]} | {r["psnr"]:.4f} | {r["one_minus_ssim"]:.5f} | {r["edge_l1"]:.5f} | {r["lpips"]:.4f} |\n'
    text='''## 4.2 DiFix引导的新视角与编辑盲区修补

新视角外推与车辆换位会暴露原始观测中的遮挡区域，使道路纹理、标线和车辆腾退位置出现模糊、拉丝或残影。本文采用冻结DiFix推理生成修补伪目标，并在参考图中对旧车ROI进行中性化，以减弱已腾退车辆外观对修补结果的引导。随后仅向静态背景与路面的颜色特征定向离线蒸馏；场景几何、动态节点与DiFix网络权重保持冻结。

实验采用Waymo场景551、552、621和31，每场景36个留出视图，共144个视图。比较未经修补的场景渲染、取消参考ROI中性化的消融分支以及完整方案；消融与完整方案均使用1224步学生更新。留出时间未进入本次学生蒸馏，但父场景权重可能已使用这些原始时间，因此这里是学生蒸馏留出，而不是从未见过的场景重建测试。实验实施的是首帧位置互换后沿交换轨迹运动，不等同于在线执行一次真实换道动作。

图4-2采用三行两列布局，两列选取不同场景的前视留出帧。所有面板均为已有渲染文件，不经过手工修补、锐化或局部替换；放大窗为同坐标原像素裁剪。第一行“HUGSIM-style”指本平台未做DiFix修补的框架渲染，而非另行复现并训练的原版HUGSIM模型。

'''
    text+=f'左列为场景{pair[0]["scene"]}第{pair[0]["frame"]}帧，右列为场景{pair[1]["scene"]}第{pair[1]["frame"]}帧；两列均为CAM_FRONT。候选通过当前视图近景窗口的伪目标一致性增益、增量ROI消融收益、边缘误差、LPIPS及画面结构丰富度自动排序，Top-6强制覆盖三个不同场景。该筛例用于展示最显著局部变化；表4-3采用全部视图，避免以筛选出的局部增益代替总体效果。\n\n'
    text+='**表4-3：四场景三分支伪目标一致性消融。** PSNR、1−SSIM与Edge-L1采用归档区域/静态有效掩膜定义；LPIPS保留归档感知指标口径，新筛例的detail-window LPIPS另表列出，不混用。\n\n'+rows
    raw,ablation,ours=[next(r for r in aggregate if r['regime']=='ref_roi_box' and r['variant']==v) for v in VARIANTS]
    text+=f'\n在归档参考ROI坐标框中，完整方案相对未修补渲染的平均PSNR提高{ours["psnr"]-raw["psnr"]:.4f} dB，相对w/o ROI提高{ours["psnr"]-ablation["psnr"]:.4f} dB。'
    text+='ROI参考掩膜位于教师参考相机，不能未经几何映射便解释为当前新视图中同一三维腾退区域；本次定性框改为直接在当前渲染视图选取并记录坐标。颜色蒸馏可以改善伪目标一致性，但不改变已有几何，图中的大尺度残影与遮挡伪影若仍存在，应保留展示，不据此宣称几何空洞已被彻底消除。\n\n'
    text+=f'FID仅用于整图特征分布：四场景合并FID-144为未修补{summary["pooled_fid"]["before"]:.2f}、w/o ROI {summary["pooled_fid"]["no_roi"]:.2f}、Ours {summary["pooled_fid"]["ours"]:.2f}。Ours相对消融分支并未在该指标上取得优势；FID-36小样本结果亦不作稳定分布优势解释。当前没有KID或独立真实新视角GT，因此不报告KID，也不将对共同Ours教师伪目标的拟合指标解释为真实新视角保真度提升；该参考选择可能偏向完整方案。\n\n'
    text+='**图4-2：两个Waymo场景的前视修补对比。** 从上到下依次为未修补框架渲染（HUGSIM-style）、不含参考ROI中性化的消融分支和完整方案。红色虚线框与放大窗在每列的三种方法间采用相同像素位置。两列来自不同场景、相同留出协议；修补前后几何与动态节点冻结。\n'
    (out/'section_4_2_draft.md').write_text(text)
    (out/'table4_3.md').write_text(rows+'\n逐场景数据、区域视图数、FID及精确来源键见table4_3_all_scenes.csv。\n')

def main(a):
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    cases,summary=discover(out)
    records=evaluate(out,cases,a.threads)
    ordered,selected,pair,weights=rank(records)
    flat=[]
    for n,r in enumerate(ordered,1):
        flat.append({k:v for k,v in dict(rank=n,**r).items() if k not in ['paths','stats','source_hashes'] and not isinstance(v,(dict,list))}|dict(crop_xyxy=json.dumps(r['crop_xyxy']),selected_top6=r in selected,selected_main=r in pair))
    csv_write(out/'all_front_candidates.csv',flat)
    csv_write(out/'candidates_ranking.csv',[dict(rank=i+1,**{k:v for k,v in r.items() if k in ['scene','frame','camera','id','score','delta_psnr_raw','delta_psnr_no_roi','delta_edge_l1_raw','delta_lpips_raw','delta_lpips_no_roi','content_score']},crop_xyxy=json.dumps(r['crop_xyxy'])) for i,r in enumerate(selected)])
    write(out/'selected_cases.json',dict(top6=selected,main_pair=pair))
    figures(out,selected,pair);aggregate=tables(out,summary);narrative(out,selected,pair,aggregate,summary)
    trace=[]
    for r in selected:
        for variant,path in r['paths'].items():trace.append(dict(scene=r['scene'],frame=r['frame'],variant=variant,path=path,sha256=r['source_hashes'][path],crop_xyxy=r['crop_xyxy']))
        trace.append(dict(scene=r['scene'],frame=r['frame'],variant='teacher_pseudo_target_NOT_renderer',path=r['target'],sha256=r['source_hashes'][r['target']]))
    write(out/'selected_image_provenance.json',trace)
    write(out/'execution_and_protocol.json',dict(cpu_only=True,gpu_render_executed=False,teacher_inference_executed=False,training_executed=False,images_manually_edited=False,
        elapsed_seconds=time.monotonic()-start,front_views_scored=len(records),all_views_in_archived_quantitative_table=144,ranking_weights=weights,
        qualitative_selection='outcome-based current-view near-field crop search: 6x8 grid, w=.34W, h=.32H, >=35% static-valid support; 3 best scenes x 2 views at least 10 frames apart',
        reference='common saved Ours DiFix pseudo-target, not real novel-view truth',
        layout=dict(rows=3,columns=2,wspace=.02,hspace=.03,row_labels=LABELS,vertical_rotation_deg=90,dpi=300),
        source_summary=dict(path=str(BASE/'multiscene_summary.json'),sha256=sha(BASE/'multiscene_summary.json')),
        paper_layout_reference='https://xdimlab.github.io/HUGSIM/',plotting_script_sha256=sha(__file__)))
    print(json.dumps(dict(output=str(out),top6=[dict(scene=r['scene'],frame=r['frame'],delta_psnr=r['delta_psnr_raw']) for r in selected],main=[dict(scene=r['scene'],frame=r['frame']) for r in pair]),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'paper_assets_export/section_4_2_difix');p.add_argument('--threads',type=int,default=4);main(p.parse_args())

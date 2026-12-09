"""Exp2 matched no-ROI distillation, fixed-target LPIPS/FID-36 and new figure."""
import argparse
import csv
import copy
import gc
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import support as io

def prepare(out,fid_weights):
    import runtime as rt
    job=rt.base.read(io.SWAP/'job.json');render=io.read(io.SWAP/'render/manifest.json');pseudo=io.read(io.SWAP/'pseudo_gt/manifest.json')
    evaluation=io.read(io.SWAP/'structure/evaluation/report.json');train=io.read(io.SWAP/'structure/train/receipt.json')
    rows=render['rows'];by={r['id']:r for r in rows};targets={r['id']:r for r in pseudo['rows']}
    selected=sorted(m['id'] for m in evaluation['metrics'] if m['kind']=='novel')
    if len(selected)!=36 or not train['geometry_and_actors_unchanged'] or train['steps']!=1224:raise ValueError('Source protocol differs')
    from integrations._shared.paths import portable_path
    def resolve(record):
        path=Path(record['path'])
        if not path.is_file():path=Path(portable_path(path))
        io.verify(dict(path=str(path),sha256=record['sha256']))
        return dict(path=str(path.resolve()),sha256=record['sha256'])
    copied=[];assets=[]
    for r in rows:
        if not targets[r['id']]['accepted']:raise ValueError('Requires the original complete accepted sample set')
        raw=by[r['id'].replace('_novel','_original')]['reference']
        record=dict(r,before=resolve(r['before']),mask=resolve(r['mask']),unneutralized_reference=resolve(raw))
        copied.append(record);assets += [record['before'],record['mask'],record['unneutralized_reference']]
        for key in ['target','valid_mask']:assets.append(resolve(targets[r['id']][key]))
    for key in selected:assets.append(io.asset(io.SWAP/'structure/evaluation'/f'{key}_after.png'))
    io.freeze(out/'rows.json',copied)
    scene_spec,resolution=rt.base.prepare_scene_spec(job['inputs']['scene_manifest']['path'],out)
    teacher=job['task']['teacher']
    for key in ['src','weights']:
        path=Path(teacher[key])
        if not path.exists():
            fallback=io.EXTERNAL/'chery_workspace/guoluosong/new_traj/Difix3D'/('src' if key=='src' else 'difix_ref')
            if fallback.exists():path=fallback
        teacher[key]=str(path.resolve())
    teacher['python']=str((io.ROOT/'integrations/novel-view-distillation/.teacher-env/bin/python').absolute())
    required=[Path(teacher['src'])/'pipeline_difix.py',Path(teacher['weights'])/'model_index.json',Path(teacher['python'])]
    missing=[str(p) for p in required if not p.is_file()]
    if missing:raise FileNotFoundError('Teacher assets: '+repr(missing))
    tpins=[]
    # Compare local teacher files to the historical hashes by weight-relative path.
    old_weights=job['task']['teacher']['weights']
    for file,expected in job['teacher_pins'].items():
        text=str(file);marker='/difix_ref/'
        candidate=Path(teacher['weights'])/text.split(marker,1)[1] if marker in text else Path(portable_path(file))
        io.verify(dict(path=str(candidate),sha256=expected));tpins.append(dict(path=str(candidate.resolve()),sha256=expected))
    fid=io.fid_path(fid_weights);lpips=io.OLD/'lpips_metric_only.pth'
    metric=rt.metric_models(lpips,device='cpu')
    inception=rt.fid_features_model(fid,device='cpu');del inception,metric;gc.collect()
    contract=rt.base.read(io.SWAP/'swap_contract.json')
    # Portable path resolution relocates the converter but cannot carry over
    # the archived source hash: the migrated file has a path-adapter preamble.
    # Keep historical NPZ/provenance pins; bind executed converter code locally.
    smpl_runtime=dict(contract['smpl_runtime'])
    for key in ['npz','provenance']:io.verify(smpl_runtime[key])
    smpl_runtime['converter']=io.asset(smpl_runtime['converter']['path'])
    files=[io.SWAP/p for p in ['job.json','render/manifest.json','pseudo_gt/manifest.json','structure/train/receipt.json','structure/evaluation/report.json','swap_contract.json']]
    files += [Path(teacher['src'])/'pipeline_difix.py',Path(teacher['weights'])/'model_index.json',lpips,fid]
    plan=dict(schema='exp2_no_roi_branch_v1',source=str(io.SWAP),manifest=resolution['resolved_manifest']['path'],
        source_checkpoint=resolve(job['inputs']['checkpoint']),job=job,smpl_runtime=smpl_runtime,
        program=resolve(job['edit_program']),teacher=teacher,teacher_pins=tpins,fid_weights=io.asset(fid),lpips_weights=io.asset(lpips),
        eval_ids=selected,training_ids=sorted(train['trained_sample_ids']),steps=1224,epochs=12,
        pins=io.pins()+[io.asset(p) for p in files]+assets,
        intervention='Only teacher reference neutralization OFF; original static/dynamic/stale-region loss mask policy unchanged',
        common_evaluation_target='Existing Ours DiFix pseudo-GT and valid masks, identical 36 source-frame/camera IDs for all branches',
        fid_definition='torch-fidelity TF-compatible Inception pool3 2048, full RGB; biased small-sample FID-36 vs fixed pseudo-GT, not real-GT reconstruction accuracy',
        lpips_definition='Strict checkpoint LPIPS-Alex, full RGB, same fixed pseudo-GT; no spatially masked LPIPS/FID',
        ssim_definition='existing loss_terms returns (1-SSIM)/2; new one_minus_ssim is twice that value',
        metric_image_precision='All three branches recomputed from exported uint8 RGB; small rounding differences from historical float-render metrics are expected',
        online_pointcloud=False,decision_model_invoked=False)
    io.freeze(out/'plan.json',plan)
    io.write(out/'preflight.json',dict(passed=True,heldout_views=36,novel_train_views=51,original_train_views=51,
        planned_steps=1224,teacher_assets_verified=len(tpins),fid_weights=str(fid),FID_weights_strict_load=True,
        LPIPS_strict_load=True,gpu_executed=False))
    print(io.read(out/'preflight.json'),flush=True)
    return plan

def load(plan):
    import runtime as rt
    for pin in plan['pins']:io.verify(pin)
    for pin in plan['teacher_pins']:io.verify(pin)
    return rt

def conditioning_module(plan):
    """Bind verified context to a fresh module, without legacy global dispatch."""
    BASE=io.ROOT/'integrations/novel-view-distillation'
    sys.path[:0]=[str(BASE/'quality_v2'),str(BASE/'conditioning_v3'),str(BASE/'lighting_v4'),str(BASE),str(io.ROOT/'integrations/novel-view-position-swap')]
    # Other native importers also use the bare name "experiment". Bind the
    # intended quality module only during import and restore the prior binding.
    quality_spec=importlib.util.spec_from_file_location('_suite_conditioning_quality',BASE/'quality_v2/experiment.py')
    quality=importlib.util.module_from_spec(quality_spec);quality_spec.loader.exec_module(quality)
    spec=importlib.util.spec_from_file_location('_suite_conditioned',BASE/'regeneration_v5/workflow.py')
    conditioned=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'experiment':quality}):spec.loader.exec_module(conditioned)
    context=copy.deepcopy(plan['job']['conditioning'])
    asset,policy=conditioned.validate_policy(context['policy_asset']['path'])
    if asset!=context['policy_asset'] or policy!=context['policy']:
        raise ValueError('Conditioning policy changed')
    if policy['checkpoint']['sha256']!=plan['source_checkpoint']['sha256']:
        raise ValueError('Conditioning policy belongs to another checkpoint')
    # frame() reads its defining module's CONTEXT, not self.conditioning.
    # Each renderer owns this fresh module; do not replace framework.Renderer
    # or quality.Renderer, as the historical configure() entry would do.
    conditioned.CONTEXT=context
    return conditioned

def renderer(plan):
    rt=load(plan)
    conditioned=conditioning_module(plan)
    base=rt.base
    # Canonical NPZ overrides the cached-PKL branch only for this model load.
    import models.human_body as human
    from third_party.smplx.smplx.utils import Struct
    resources=plan['smpl_runtime']
    for value in resources.values():io.verify(value)
    spec=importlib.util.spec_from_file_location('_suite_smpl_converter',resources['converter']['path'])
    converter=importlib.util.module_from_spec(spec);spec.loader.exec_module(converter)
    with rt.np.load(resources['npz']['path'],allow_pickle=False) as z:body=converter.unpack_from_npz(z)
    original=human.SMPLLayer
    def layer(*args,**kwargs):return original(*args,**dict(kwargs,model_path=None,data_struct=Struct(**body)))
    with patch.object(human,'SMPLLayer',layer):backend,owner,_,_=base.load_backend(dict(manifest=plan['manifest']))
    spec=importlib.util.spec_from_file_location('_suite_swap',io.ROOT/'integrations/novel-view-position-swap/preview.py')
    swap=importlib.util.module_from_spec(spec);spec.loader.exec_module(swap)
    spec=importlib.util.spec_from_file_location('_suite_guards',io.ROOT/'integrations/novel-view-swap-distillation/guards.py')
    guards=importlib.util.module_from_spec(spec);spec.loader.exec_module(guards)
    class Adapter(conditioned.ConditionedRenderer):
        def __init__(self):
            self.backend=backend;self.spec=owner.spec;self.torch=rt.torch;self.trainer=backend.trainer
            self.light=self.trainer.models['GlobalLighting'];context=conditioned.CONTEXT
            if conditioned.lighting_fingerprint(self.light)!=context['global_lighting_fingerprint']:raise ValueError('Frozen lighting changed')
            self.conditioning=context['policy'];frames=tuple(int(f) for f in backend.dataset.train_timesteps)
            if frames!=tuple(self.conditioning['source_train_frames']):raise ValueError('Source split changed')
            if max(1,self.trainer.num_full_images-1)!=self.conditioning['time_denominator']:raise ValueError('Lighting training clock changed')
            self.tables=conditioned.build_tables(self.light,backend.cameras_data,frames,self.conditioning['time_denominator'])
            with rt.np.load(plan['program']['path']) as z:program={k:z[k].copy() for k in z.files}
            self.state=guards.DeferredSceneState(swap.TranslationSwap(backend,program))
        def select_row(self,row):self.state.select(row['source_frame'],row['kind']=='novel')
        def close(self):
            try:self.state.close()
            finally:self.backend.close()
    return Adapter()

def train(out,plan):
    rt=load(plan);torch,np=rt.torch,rt.np
    folder=out/'no_roi/train'
    if (folder/'receipt.json').exists():io.verify(io.read(folder/'receipt.json')['checkpoint']);return
    folder.mkdir(parents=True,exist_ok=False)
    from PIL import Image
    from quality_policy import PROFILES,select_parameters,epoch_schedule,loss_terms,objective,clamp_color_update
    from contracts import merge_checkpoint,check_checkpoint_invariants
    rows=io.read(out/'no_roi/pseudo_gt/manifest.json')['rows']
    for row in rows:
        for key in ['target','valid_mask']:io.verify(row[key])
    actual=sorted(r['id'] for r in rows if r['split']=='train')
    if actual!=plan['training_ids']:raise ValueError('Training row set changed; cannot keep 1224-step comparison')
    groups={k:[r for r in rows if r['split']=='train' and r['kind']==k] for k in ['novel','original']}
    r=renderer(plan)
    try:
        # Validate current native renderer against all archived source images
        # before updates, without claiming historical frozen-code admission.
        maximum=0.
        for row in rows:
            io.stop();r.select_row(row);data=r.frame(row['ego_to_world'],row['source_frame'],row['camera_id'])
            with torch.no_grad():pred=(r.rgb(data)['rgb'].clamp(0,1).cpu().numpy()*255).round().astype('uint8')
            original=np.array(Image.open(row['before']['path']).convert('RGB'))
            maximum=max(maximum,float(np.abs(pred.astype(float)-original).mean()/255.))
            if maximum>.005:raise ValueError('Renderer baseline differs from accepted source: '+row['id'])
        profile=PROFILES['structure'];selected,groups_opt=select_parameters(r.trainer,profile)
        initial={k:p.detach().clone() for k,p in selected.items()};optimizer=torch.optim.Adam(groups_opt,eps=1e-8)
        rng=np.random.default_rng(20261108);steps=0
        with (folder/'steps.jsonl').open('w',buffering=1) as log:
            for epoch in range(12):
                for row in epoch_schedule(groups,profile,rng):
                    io.stop();r.select_row(row);data=r.frame(row['ego_to_world'],row['source_frame'],row['camera_id'])
                    pred=r.rgb(data)['rgb'].clamp(0,1)
                    target=torch.as_tensor(np.array(Image.open(row['target']['path']).convert('RGB')),device='cuda',dtype=pred.dtype)/255.
                    mask=torch.as_tensor(np.array(Image.open(row['valid_mask']['path']).convert('L'))>0,device='cuda')
                    terms=loss_terms(pred,target,mask);loss=objective(terms,profile)
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    gradients=[p.grad for p in selected.values() if p.grad is not None]
                    if not gradients or any(not torch.isfinite(g).all() for g in gradients):raise RuntimeError('Missing/nonfinite color gradients')
                    optimizer.step();clamp_color_update(selected,initial);steps+=1
                    log.write(__import__('json').dumps(dict(step=steps,id=row['id'],loss=float(loss.detach())))+'\n')
                    if steps%51==0:print('No-ROI updates',steps,'/1224',flush=True)
        if steps!=1224:raise RuntimeError('Mismatched update budget')
        parent=torch.load(plan['source_checkpoint']['path'],map_location='cpu',mmap=True,weights_only=False)
        torch.save(merge_checkpoint(parent,selected),folder/'checkpoint_distilled.pth');del parent
        parent=torch.load(plan['source_checkpoint']['path'],map_location='cpu',mmap=True,weights_only=False)
        candidate=torch.load(folder/'checkpoint_distilled.pth',map_location='cpu',mmap=True,weights_only=False)
        changed=check_checkpoint_invariants(parent,candidate)
        io.write(folder/'receipt.json',dict(completed=True,steps=steps,changed_weights=changed,geometry_and_actors_unchanged=True,
            checkpoint=io.asset(folder/'checkpoint_distilled.pth'),baseline_rgb_max_mean_difference=maximum,
            roi_neutralization=False,original_loss_mask_policy_retained=True,online_pointcloud=False,decision_model_invoked=False))
    finally:r.close()

def rerender(out,plan):
    rt=load(plan);torch,np=rt.torch,rt.np
    folder=out/'no_roi/evaluation'
    if (folder/'receipt.json').exists():
        for pin in io.read(folder/'receipt.json')['images']:io.verify(pin)
        return
    folder.mkdir(parents=True,exist_ok=False);receipt=io.read(out/'no_roi/train/receipt.json');io.verify(receipt['checkpoint'])
    r=renderer(plan)
    from PIL import Image
    try:
        r.trainer.resume_from_checkpoint(receipt['checkpoint']['path'],load_only_model=True)
        rt.align_trainer_device(r.trainer,torch.device('cuda'))
        # Refresh aliases and edit state after native node loaders reallocate tensors.
        for name,state in r.backend.env.models.items():
            for field in state:state[field]=getattr(r.trainer.models[name],field)
        # Rebuild the adapter around the newly loaded actor tensor alias.
        from preview import TranslationSwap
        spec=importlib.util.spec_from_file_location('_no_roi_deferred',io.ROOT/'integrations/novel-view-swap-distillation/guards.py')
        guards=importlib.util.module_from_spec(spec);spec.loader.exec_module(guards)
        with np.load(plan['program']['path']) as z:program={k:z[k].copy() for k in z.files}
        r.state=guards.DeferredSceneState(TranslationSwap(r.backend,program))
        rows={r['id']:r for r in io.read(out/'rows.json')};assets=[]
        for key in plan['eval_ids']:
            io.stop();row=rows[key];r.select_row(row);data=r.frame(row['ego_to_world'],row['source_frame'],row['camera_id'])
            with torch.no_grad():image=(r.rgb(data)['rgb'].clamp(0,1).cpu().numpy()*255).round().astype('uint8')
            path=folder/f'{key}_after.png';Image.fromarray(image).save(path);assets.append(io.asset(path))
        io.write(folder/'receipt.json',dict(completed=True,fresh_gpu_renders=36,images=assets,checkpoint=receipt['checkpoint']))
    finally:r.close()

def metrics(out,plan,include_branch):
    rt=load(plan);np,torch=rt.np,rt.torch
    from PIL import Image
    from quality_policy import loss_terms
    targets={r['id']:r for r in io.read(io.SWAP/'pseudo_gt/manifest.json')['rows']}
    cached=None
    if (out/'metrics_existing.json').exists():
        candidate=io.read(out/'metrics_existing.json')
        if candidate.get('plan_sha256')==io.sha(out/'plan.json'):
            if not include_branch:return
            cached=candidate
    if include_branch:
        for pin in io.read(out/'no_roi/evaluation/receipt.json')['images']:io.verify(pin)
    model=rt.metric_models(plan['lpips_weights']['path']);inception=rt.fid_features_model(plan['fid_weights']['path'])
    variants=['before','ours']+(['no_roi'] if include_branch else [])
    saved={k:[] for k in variants};features={k:[] for k in variants+['target']}
    if cached is not None:
        for k in ['before','ours']:saved[k]=cached['per_view'][k]
        with np.load(out/'metrics_existing_features.npz') as z:
            for k in ['before','ours','target']:features[k]=list(z[k])
    for key in plan['eval_ids']:
        io.stop();row=targets[key];target=np.array(Image.open(row['target']['path']).convert('RGB'))
        mask=torch.as_tensor(np.array(Image.open(row['valid_mask']['path']).convert('L'))>0,device='cuda')
        target_tensor=torch.as_tensor(target,device='cuda',dtype=torch.float32)/255.
        if cached is None:features['target'].append(rt.fid_features(inception,target))
        for variant in (['no_roi'] if cached is not None else variants):
            path=Path(row['before']['path']) if variant=='before' else (io.SWAP/'structure/evaluation'/f'{key}_after.png' if variant=='ours' else out/'no_roi/evaluation'/f'{key}_after.png')
            image=np.array(Image.open(path).convert('RGB'));value=torch.as_tensor(image,device='cuda',dtype=torch.float32)/255.
            with torch.no_grad():
                terms=loss_terms(value,target_tensor,mask);mse=(value-target_tensor).square()[mask].mean()
                record=dict(id=key,psnr=float(-10*torch.log10(mse.clamp_min(1e-12))),l1=float(terms['l1']),
                    one_minus_ssim=2*float(terms['ssim']),legacy_ssim_loss=float(terms['ssim']),edge_l1=float(terms['edge']),
                    lpips=rt.lpips_value(model,image,target),image=io.asset(path))
            saved[variant].append(record);features[variant].append(rt.fid_features(inception,image))
    aggregate={}
    for variant in variants:
        aggregate[variant]={k:float(np.mean([r[k] for r in saved[variant]])) for k in ['psnr','l1','one_minus_ssim','edge_l1','lpips']}
        aggregate[variant]['FID_36']=rt.fid_low_rank(features[variant],features['target'])
    name='metrics_all' if include_branch else 'metrics_existing'
    io.write(out/(name+'.json'),dict(plan_sha256=io.sha(out/'plan.json'),variants=aggregate,per_view=saved,reference='common existing Ours DiFix pseudo-GT',
        classic_metrics='saved common static-valid mask',LPIPS_FID='full RGB; no masking; FID-36 is severely sample-biased and not real-GT fidelity',
        fid_weights=plan['fid_weights'],lpips_weights=plan['lpips_weights'],ssim='one_minus_ssim = 2*legacy_ssim_loss'))
    np.savez_compressed(out/(name+'_features.npz'),**{k:np.stack(v) for k,v in features.items()})
    with (out/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['variant']+list(next(iter(aggregate.values()))));writer.writeheader()
        for variant,values in aggregate.items():writer.writerow(dict(variant=variant,**values))
    if include_branch:figure(out,plan,aggregate)

def figure(out,plan,aggregate):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    key='0034_1_novel';target=next(r for r in io.read(io.SWAP/'pseudo_gt/manifest.json')['rows'] if r['id']==key)
    paths=[target['before']['path'],str(out/'no_roi/evaluation'/f'{key}_after.png'),str(io.SWAP/'structure/evaluation'/f'{key}_after.png')]
    fig,axes=plt.subplots(2,3,figsize=(14,9),gridspec_kw=dict(height_ratios=[1,.65]))
    labels=['w/o repair','DiFix, no ROI neutralization','Ours: ROI + DiFix + distillation']
    for ax,path,label in zip(axes[0],paths,labels):ax.imshow(Image.open(path));ax.set_title(label,fontsize=12);ax.axis('off')
    for ax,path in zip(axes[1],paths):ax.imshow(Image.open(path).crop((120,350,620,590)));ax.axis('off')
    fig.subplots_adjust(bottom=.25,top=.9,hspace=.1)
    fig.suptitle('Exp 2 — matched 36-view TranslationSwap ablation',fontsize=17)
    keys=['psnr','l1','one_minus_ssim','edge_l1','lpips','FID_36'];rows=[]
    for variant in ['before','no_roi','ours']:rows.append([variant]+[f'{aggregate[variant][k]:.5f}' for k in keys])
    tableax=fig.add_axes([.06,.055,.88,.16]);tableax.axis('off')
    table=tableax.table(cellText=rows,colLabels=['variant']+keys,bbox=[0,0,1,1]);table.auto_set_font_size(False);table.set_fontsize(10)
    fig.text(.06,.025,'Fixed Ours pseudo-GT; classical metrics masked, LPIPS/FID full RGB. FID-36 is sample-biased; no measured novel-view GT.',fontsize=10)
    fig.savefig(out/'exp2_updated.png',dpi=400);fig.savefig(out/'exp2_updated.pdf');plt.close(fig)
    text='# Exp2 no-ROI matched ablation\n\nOnly teacher reference neutralization is disabled; stale-region/dynamic loss masks remain fixed in policy. Same initialization, 1224 student updates, independent new candidate renders. All branches use common existing Ours pseudo-GT and masks for evaluation, which may favor the Ours teacher and is not measured novel-view truth. LPIPS/FID are full-image; classical scores are masked. FID-36 is strongly biased/singular-sample limited.\n\n'+__import__('json').dumps(aggregate,indent=2)+'\n\nSSIM convention: one_minus_ssim=2*historical (1-SSIM)/2 loss. No historical reports were rewritten.\n'
    (out/'REPORT.md').write_text(text)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','metrics-existing','teacher','train','rerender','metrics','all'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--fid-weights',type=Path);p.add_argument('--dry-run',action='store_true');a=p.parse_args();out=io.output(a.output)
    if a.stage=='prepare' or not (out/'plan.json').exists():plan=prepare(out,a.fid_weights)
    else:plan=io.read(out/'plan.json')
    if a.stage=='prepare' or a.dry_run:
        print({'prepared':True,'output':str(out),'stages':['metrics-existing','teacher','train','rerender','metrics'],'gpu_executed':False});return
    rt=load(plan)
    # Load policy helpers without running any frozen stage dispatcher.
    sys.path.insert(0,str(io.ROOT/'integrations/novel-view-distillation/quality_v2'))
    with io.gpu():
        stages=['metrics-existing','teacher','train','rerender','metrics'] if a.stage=='all' else [a.stage]
        for stage in stages:
            if stage=='metrics-existing':metrics(out,plan,False)
            elif stage=='teacher':
                command=[plan['teacher']['python'],'-u','-B',str(io.HERE/'teacher_no_roi.py'),'--output',str(out)]
                subprocess.run(command,env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'),check=True)
            elif stage=='train':train(out,plan)
            elif stage=='rerender':rerender(out,plan)
            elif stage=='metrics':metrics(out,plan,True)
            gc.collect();rt.torch.cuda.empty_cache()

if __name__=='__main__':main()

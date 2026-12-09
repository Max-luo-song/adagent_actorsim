"""DiFix subprocess using the existing teacher environment; no teacher updates."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import support as io

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args();out=a.output.resolve()
    plan=io.read(out/'plan.json')
    for pin in plan['pins']:io.verify(pin)
    for pin in plan['teacher_pins']:io.verify(pin)
    spec=importlib.util.spec_from_file_location('_frozen_teacher_loader',io.ROOT/'integrations/novel-view-distillation/teacher.py')
    teacher=importlib.util.module_from_spec(spec);spec.loader.exec_module(teacher)
    if a.check_only:
        components=teacher.components(plan['teacher'])
        print(dict(teacher_components_imported=[c.__name__ for c in components],gpu_executed=False));return
    destination=out/'no_roi/pseudo_gt'
    if (destination/'manifest.json').exists():return
    destination.mkdir(parents=True,exist_ok=False)
    pipe=teacher.load(plan['teacher']);records=[]
    for row in io.read(out/'rows.json'):
        io.stop();key=row['id']
        before=np.array(Image.open(row['before']['path']).convert('RGB'))
        reference=np.array(Image.open(row['unneutralized_reference']['path']).convert('RGB'))
        mask=np.array(Image.open(row['mask']['path']).convert('L'))>0
        if row['kind']=='novel':
            generator=torch.Generator(device='cuda').manual_seed(20261108+row['source_frame']*3+row['camera_id'])
            with torch.inference_mode():
                result=pipe('remove degradation',image=Image.fromarray(before),ref_image=Image.fromarray(reference),
                    height=before.shape[0],width=before.shape[1],num_inference_steps=1,timesteps=[199],guidance_scale=0.,generator=generator).images[0]
            target=np.array(result.convert('RGB'))
            valid=mask&(np.abs(target.astype(float)-before).mean(-1)/255.<=.35)
        else:target=reference;valid=mask
        if target.shape!=before.shape or valid.mean()<.05:raise RuntimeError('Rejected teacher target: '+key+'; budget not silently reduced')
        target_path=destination/f'{key}_target.png';mask_path=destination/f'{key}_valid.png'
        Image.fromarray(target).save(target_path);Image.fromarray(valid.astype('uint8')*255).save(mask_path)
        records.append(dict(row,target=io.asset(target_path),valid_mask=io.asset(mask_path),reference_sanitized=False))
        print('No-ROI teacher',len(records),'/',len(io.read(out/'rows.json')),key,flush=True)
    io.write(destination/'manifest.json',dict(completed=True,rows=records,teacher_frozen=True,teacher_trained=False,
        roi_neutralization=False,loss_dynamic_and_stale_roi_masks_unchanged=True,identity_fallback=False))

if __name__=='__main__':main()

"""Read every pilot camera/laser packet using CPU DataLoaders and native methods."""
import argparse
import ast
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from imageio.v2 import imread
from .prepare import load_protocols,key,write
from .raw_lidar import ROOT,RUNS
from .lidar_dataset import PacketDataset,NativeAdapter

def identity(batch):return batch[0]

def native_lidar_reader(adapter):
    source=RUNS/'sources/LiDAR-GS/scene/dataset_readers.py'
    tree=ast.parse(source.read_text());scope=dict(os=os,np=np,NamedTuple=NamedTuple)
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('CameraInfo','GT_readCamerasFromTransforms')]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
    count=0
    for model in [0]+adapter.get_dynamic_obj_id_list():
        cameras,points,_=scope['GT_readCamerasFromTransforms'](model,adapter,str(adapter.dataset.folder.parent),'unused',False)
        if not cameras or not len(points):raise ValueError('Native LiDAR reader failed model '+str(model))
        for camera in cameras:
            assert camera.image.shape==(adapter.h,adapter.w,3)
            assert camera.width==adapter.w and camera.height==adapter.h
            assert np.isfinite(camera.R).all() and np.isfinite(camera.T).all()
        count+=len(cameras)
    return dict(native_lidargs_reader_executed=True,native_lidargs_model_camera_records=count)

def native_camera_loader(protocol):
    source=RUNS/'sources/native_hugsim'
    scope=dict(os=os,np=np,json=json,torch=torch,NamedTuple=NamedTuple,imread=imread,nn=nn)
    reader=(source/'scene/dataset_readers.py').read_text()
    tree=ast.parse(reader.replace('.cuda()', '.to("cpu")'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('CameraInfo','readHUGSIMCameras')]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source/'scene/dataset_readers.py'), 'exec'),scope)
    camera=(source/'scene/cameras.py').read_text().replace('.cuda()', '.to(self.data_device)')
    tree=ast.parse(camera)
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('Camera','loadCam','cameraList_from_camInfos')]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source/'scene/cameras.py'),'exec'),scope)
    tr,te,verts=scope['readHUGSIMCameras'](str(RUNS/'hugsim_data'/key(protocol)),
                                           'waymo' if protocol['dataset']=='Waymo' else 'nuscenes',False)
    args=SimpleNamespace(model=SimpleNamespace(data_device='cpu'))
    scope['Dataset']=Dataset
    dataset_source=ast.parse((source/'utils/dataset.py').read_text())
    selected=[n for n in dataset_source.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('HUGSIM_dataset','hugsim_collate')]
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source/'utils/dataset.py'),'exec'),scope)
    counts=[]
    for infos in (tr,te):
        cameras=scope['cameraList_from_camInfos'](infos,args)
        dataset=scope['HUGSIM_dataset'](cameras,'waymo' if protocol['dataset']=='Waymo' else 'nuscenes')
        count=0
        for batch in DataLoader(dataset,batch_size=1,num_workers=0,collate_fn=scope['hugsim_collate']):
            _,_,rgb,semantic,_,_,mask=batch
            assert rgb.ndim==3 and rgb.shape[0]==3 and torch.isfinite(rgb).all()
            assert semantic.shape[-2:]==rgb.shape[-2:] and mask.shape==rgb.shape[-2:]
            count+=1
        counts.append(count);del dataset,cameras;gc.collect()
    assert counts==[len(protocol['train_frames'])*len(protocol['cameras']),len(protocol['test_samples'])]
    return dict(training_camera_views=counts[0],test_camera_views=counts[1],rigid_tracks=len(verts),
        native_dataset_code_used=True,device_only_execution_adapter='native Camera/reader CUDA allocations redirected to CPU in memory; training files unchanged',
        native_gaussian_gpu_constructor_tested=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',action='append');p.add_argument('--native-lidar-reader-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);reports=[]
    for item,protocol in load_protocols(a.scene or ['621','scene-0000']):
        if a.native_lidar_reader_only:
            path=RUNS/'bootstrap'/f'cpu_full_loader_{key(protocol)}.json'
            result=json.loads(path.read_text());adapter=NativeAdapter(protocol)
            result.update(native_lidar_reader(adapter));write(path,result);reports.append(result)
            del adapter;gc.collect();continue
        frames=0;hit=0;max_pose=0.
        for packet in DataLoader(PacketDataset(protocol),batch_size=1,num_workers=0,collate_fn=identity):
            assert packet['range'].shape==packet['hit'].shape==packet['valid_ray'].shape
            assert np.isfinite(packet['range']).all() and np.all(packet['range']>=0)
            assert np.all(np.diff(packet['beam_inclinations'])>0)
            assert np.all(packet['hit']<=packet['valid_ray'])
            pose=packet['lidar_to_world'];max_pose=max(max_pose,float(np.max(abs(np.linalg.inv(pose)@pose-np.eye(4)))))
            hit+=int(packet['hit'].sum());frames+=1
        adapter=NativeAdapter(protocol)
        for m in adapter.get_dynamic_obj_id_list():
            assert len(adapter.get_obj_pcd(m))>=64
            for i in adapter.get_obj_frames(m):assert np.isfinite(adapter.get_obj2lidar(i,m)).all()
        native=dict(**native_lidar_reader(adapter),lidar_frames_read=frames,observed_return_bins=hit,world_matrix_closure_max=max_pose,
            background_seed_points=len(adapter.get_static_pcd()),dynamic_models=len(adapter.get_dynamic_obj_id_list()),
            ray_drop_ground_truth_available=protocol['dataset']=='Waymo',camera_depth_used=False)
        del adapter;gc.collect()
        camera=native_camera_loader(protocol)
        result=dict(dataset=protocol['dataset'],scene=protocol['scene'],passed=True,**native,**camera)
        reports.append(result);write(RUNS/'bootstrap'/f'cpu_full_loader_{key(protocol)}.json',result)
        print(json.dumps(result),flush=True)
    write(RUNS/'bootstrap/cpu_end_to_end_data.json',reports)

if __name__=='__main__':main()

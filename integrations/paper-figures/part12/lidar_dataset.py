"""CPU data adapter implementing upstream LiDAR-GS GT-loader methods."""
import json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from .geometry import directions,require_full_circle
from .raw_lidar import RUNS
from .prepare import key

class PacketDataset(Dataset):
    def __init__(self,protocol):
        self.protocol=protocol;self.folder=RUNS/'lidar_data'/key(protocol)/'frames'
        self.frames=list(range(protocol['start_timestep'],protocol['end_timestep_inclusive']+1))
    def __len__(self):return len(self.frames)
    def __getitem__(self,index):
        frame=self.frames[index]
        with np.load(self.folder/f'{frame:06d}.npz') as p:
            return {k:p[k].copy() for k in p.files}

class NativeAdapter:
    def __init__(self,protocol,build_seeds=True):
        from threadpoolctl import threadpool_limits
        self._blas_limit=threadpool_limits(limits=2,user_api='blas')
        self.protocol=protocol;self.dataset=PacketDataset(protocol);self.train=True
        self.frameid_2_timestep=self.dataset.frames
        self.packets=[self.dataset[i] for i in range(len(self.dataset))]
        first=self.packets[0];self.beams=first['beam_inclinations'];self.h,self.w=first['range'].shape
        for packet in self.packets:
            require_full_circle(packet['hfov'])
            if packet['range'].shape!=(self.h,self.w) or not np.allclose(packet['beam_inclinations'],self.beams,rtol=0,atol=1e-12):
                raise ValueError('Sequence changes angular calibration; fixed-grid native renderer cannot silently reuse first-frame rays')
        self.origin=np.linalg.inv(first['lidar_to_world'])
        self.poses=[self.origin@p['lidar_to_world'] for p in self.packets]
        self.range_views=[];self.valid=[]
        for p in self.packets:
            in_range=p['hit']&(p['range']<=80)
            self.range_views.append(np.stack((in_range,np.where(in_range,np.clip(p['intensity'],0,1),0),
                                             np.where(in_range,p['range'],0)),axis=-1).astype(np.float32))
            self.valid.append((p['valid_ray']&(p['range']<=80)).astype(np.float32))
        anns=json.loads((Path(protocol['source_data'])/'instances/instances_info.json').read_text())
        self.ann={};self.pose={};self.size={};self.obj_points={};self.static=[]
        for track,a in anns.items():
            model=int(track)+1;self.ann[model]=[];self.pose[model]={};self.size[model]={}
            f=a['frame_annotations']
            for frame,pose,size in zip(f['frame_idx'],f['obj_to_world'],f['box_size']):
                if frame in self.dataset.frames:
                    idx=frame-protocol['start_timestep'];self.ann[model].append(idx)
                    self.pose[model][idx]=self.origin@np.asarray(pose);self.size[model][idx]=np.asarray(size)
        if build_seeds:self.seed()

    def seed(self):
        rng=np.random.default_rng(0);obj={m:[] for m in self.ann}
        for i,frame in enumerate(self.dataset.frames):
            if frame not in self.protocol['train_frames']:continue
            p=self.packets[i]
            xyz=p['raw_xyz'] if 'raw_xyz' in p else (directions(self.beams,self.w)*p['range'][...,None])[p['hit']]
            xyz=xyz[np.linalg.norm(xyz,axis=1)<=80]
            xyz=xyz@self.poses[i][:3,:3].T+self.poses[i][:3,3]
            available=np.ones(len(xyz),bool)
            for model in self.ann:
                if i not in self.pose[model]:continue
                inv=np.linalg.inv(self.pose[model][i]);local=xyz@inv[:3,:3].T+inv[:3,3]
                inside=np.all(abs(local)<self.size[model][i]/2+.05,axis=1);available&=~inside
                selected=local[inside]
                if len(selected):obj[model].append(selected[rng.choice(len(selected),min(len(selected),200),replace=False)])
            selected=xyz[available]
            if len(selected):self.static.append(selected[rng.choice(len(selected),min(len(selected),1500),replace=False)])
        self.static=np.concatenate(self.static).astype(np.float32)
        for model,points in obj.items():
            if points:
                xyz=np.concatenate(points)
                if len(xyz)>=64:self.obj_points[model]=xyz[rng.choice(len(xyz),min(len(xyz),5000),replace=False)].astype(np.float32)
        if not len(self.static):raise ValueError('No training background seed points')

    def get_frames_nums(self):return len(self.dataset)
    def get_lidar_res(self):return self.w,self.h
    def get_beam_inclination(self):return self.beams
    def getlidar2world(self):return self.poses
    def get_rangeview(self,i):return self.range_views[i]
    def get_mask(self,i):return self.valid[i]
    def get_static_pcd(self):return self.static
    def get_dynamic_obj_id_list(self):return sorted(self.obj_points)
    def get_obj_frames(self,model):return self.ann[model]
    def get_obj_pcd(self,model):return self.obj_points[int(model)]
    def get_obj2lidar(self,i,model,newcar_render=None):return np.linalg.inv(self.poses[i])@self.pose[int(model)][i]

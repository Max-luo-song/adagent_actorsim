"""Shared-data initialization adapter; no test-frame points or trained weights."""
import json
import pickle
from pathlib import Path
import numpy as np
from PIL import Image
from plyfile import PlyData,PlyElement
from .raw_lidar import RUNS
from .geometry import directions
from .prepare import key,write

def ply(path,xyz,rgb):
    values=np.empty(len(xyz),dtype=[('x','f4'),('y','f4'),('z','f4'),('red','u1'),('green','u1'),('blue','u1')])
    for j,name in enumerate(('x','y','z')):values[name]=xyz[:,j]
    for j,name in enumerate(('red','green','blue')):values[name]=np.clip(rgb[:,j],0,255).astype('u1')
    PlyData([PlyElement.describe(values,'vertex')],text=False).write(str(path))

def seed(protocol):
    folder=RUNS/'hugsim_data'/key(protocol);meta=json.loads((folder/'meta_data.json').read_text())
    bridge=json.loads((folder/'bridge_contract.json').read_text());world=np.asarray(bridge['metadata_world_from_source'])
    fronts={f['source_frame']:f for f in meta['frames'] if f['camera_id']==0};rng=np.random.default_rng(0)
    background=[];colors=[];ground=[];groundcolors=[];heights=[]
    for frame in protocol['train_frames']:
        data=np.load(RUNS/'lidar_data'/key(protocol)/'frames'/f'{frame:06d}.npz')
        if 'raw_xyz' in data:xyz=data['raw_xyz']
        else:xyz=(directions(data['beam_inclinations'],data['range'].shape[1])*data['range'][...,None])[data['hit']]
        pose=world@data['lidar_to_world'];xyz=xyz@pose[:3,:3].T+pose[:3,3]
        record=fronts[frame];w2c=np.linalg.inv(record['camtoworld']);k=np.array(record['intrinsics'])
        cam=xyz@w2c[:3,:3].T+w2c[:3,3];uv=cam@k.T;uv=uv[:,:2]/np.maximum(uv[:,2:],1e-6)
        u=np.rint(uv[:,0]).astype(int);v=np.rint(uv[:,1]).astype(int)
        visible=(cam[:,2]>1)&(cam[:,2]<80)&(u>=0)&(u<record['width'])&(v>=0)&(v<record['height'])
        idx=np.flatnonzero(visible)
        order=np.argsort(cam[idx,2],kind='stable');idx=idx[order]
        _,nearest=np.unique(v[idx]*record['width']+u[idx],return_index=True);idx=idx[nearest]
        u=u[idx];v=v[idx];xyz=xyz[idx];cam=cam[idx]
        rgb=np.array(Image.open(folder/record['rgb_path']))[v,u]
        sem=np.load(folder/'semantics/cam_0'/f'{frame:06d}.npy')[v,u]
        static=np.ones(len(xyz),bool)
        for track,pose in record['dynamics'].items():
            inv=np.linalg.inv(pose);local=xyz@inv[:3,:3].T+inv[:3,3]
            vertices=np.asarray(meta['verts'][track]);low=vertices.min(axis=0);high=vertices.max(axis=0)
            static&=~np.all((local>low-.15)&(local<high+.15),axis=1)
        road=(sem<=1)&static
        if road.sum():
            good=np.flatnonzero(road);take=rng.choice(good,min(1000,len(good)),replace=False)
            ground.append(xyz[take]);groundcolors.append(rgb[take]);heights.extend(cam[take,1].tolist())
        bg=np.flatnonzero(static&~road)
        if len(bg):
            take=rng.choice(bg,min(1500,len(bg)),replace=False);background.append(xyz[take]);colors.append(rgb[take])
    if not ground or not background:raise ValueError('No valid training-only seed points')
    height=float(np.median(heights));frontposes=np.array([fronts[f]['camtoworld'] for f in sorted(fronts)])
    g=np.concatenate(ground);c=np.concatenate(groundcolors)
    # Same local camera-height flattening used by native multi-plane initializer.
    from scipy.spatial import cKDTree
    _,idx=cKDTree(frontposes[:-1,:3,3]).query(g)
    nearest=frontposes[idx];inv=np.linalg.inv(nearest);local=np.einsum('nij,nj->ni',inv[:,:3,:3],g)+inv[:,:3,3]
    local[:,1]=height;g=np.einsum('nij,nj->ni',nearest[:,:3,:3],local)+nearest[:,:3,3]
    # LiDAR contains no sky returns. A plain LiDAR seed would systematically
    # handicap the RGB baseline's sky. Seed its existing SH Background (no new
    # Sky/PBR module) from TRAIN sky pixels on a disclosed 180m initialization
    # shell. These are synthetic image-model seeds, NEVER measured laser points.
    sky_points=[];sky_colors=[]
    for record in meta['frames']:
        if record['source_frame'] not in protocol['train_frames']:continue
        frame=record['source_frame'];camid=record['camera_id']
        mask=np.load(folder/'semantics'/f'cam_{camid}'/f'{frame:06d}.npy')==10
        y,x=np.where(mask)
        if not len(x):continue
        take=rng.choice(len(x),min(64,len(x)),replace=False);x=x[take];y=y[take]
        k=np.asarray(record['intrinsics']);pose=np.asarray(record['camtoworld'])
        rays=np.c_[(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones(len(x))]
        rays=rays/np.linalg.norm(rays,axis=1,keepdims=True)*180.
        sky_points.append(rays@pose[:3,:3].T+pose[:3,3]);sky_colors.append(np.asarray(Image.open(folder/record['rgb_path']))[y,x])
    if sky_points:
        background+=sky_points;colors+=sky_colors
    ply(folder/'points3d.ply',np.concatenate(background),np.concatenate(colors))
    ply(folder/'ground_points3d.ply',g,c)
    commands=[]
    for i,p in enumerate(frontposes):
        rel=np.linalg.inv(p)@frontposes[min(i+20,len(frontposes)-1)]
        commands.append(0 if rel[0,3]>2.5 else 1 if rel[0,3]<-2.5 else 2)
    with (folder/'ground_param.pkl').open('wb') as f:pickle.dump((frontposes,height,commands),f,protocol=4)
    bridge.update(initialization_status='training-only measured LiDAR points; native local multi-plane ground flattening',
        initialization_is_original_monocular_preprocessor=False,
        sky_initialization='TRAIN-image sky pixels on 180m SH-background seed shell; not measured LiDAR; no separate Sky module',
        sky_seed_points=sum(len(x) for x in sky_points),
        background_seed_points=sum(len(x) for x in background),ground_seed_points=len(g),front_cam_height_m=height)
    write(folder/'bridge_contract.json',bridge)
    return bridge

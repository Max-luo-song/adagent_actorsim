"""Full-circle LiDAR adapter matching upstream CUDA pixel centers exactly."""
import math
import numpy as np

def native_car_transform(source_obj_to_world,source_box_size):
    # Native benz templates use a bottom-face origin and negative local y.
    # Dataset annotations use a centered x-length/y-width/z-height box.
    basis=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1.]])
    offset=np.eye(4);offset[1,3]=float(source_box_size[2])/2
    return np.asarray(source_obj_to_world)@basis@offset

def native_car_vertices(source_box_size):
    length,width,height=source_box_size
    return np.array([[x,y,z] for x in (-length/2,length/2) for y in (-height,0) for z in (-width/2,width/2)])

def require_full_circle(hfov):
    value=float(hfov)
    if not math.isclose(value,2*math.pi,rel_tol=0,abs_tol=1e-6):
        raise ValueError(f'Upstream surfel kernel supports 2*pi radians only; received hfov={value}. No FOV rescaling is permitted.')

def settings_360(**kwargs):
    """Drop a *validated redundant* full-circle field, never a 120-degree FOV."""
    require_full_circle(kwargs.pop('hfov',2*math.pi))
    from diff_lidargs_surfel_rasterization import GaussianRasterizationSettings
    return GaussianRasterizationSettings(**kwargs)

def directions(beam_inclinations,width):
    # CUDA forward.cu uses integer pixel centers, NOT u+0.5, and descending rows.
    beams=np.asarray(beam_inclinations,dtype=np.float64)
    if len(beams)<2 or np.any(np.diff(beams)<=0):raise ValueError('Beam angles must be strictly ascending')
    azimuth=math.pi-np.arange(width,dtype=np.float64)*2*math.pi/width
    elevation=beams[::-1,None]
    return np.stack(np.broadcast_arrays(np.cos(elevation)*np.cos(azimuth),
        np.cos(elevation)*np.sin(azimuth),np.sin(elevation)),axis=-1)

def project(points,beams,width):
    p=np.asarray(points); azimuth=np.arctan2(p[:,1],p[:,0]); elevation=np.arctan2(p[:,2],np.linalg.norm(p[:,:2],axis=1))
    col=np.mod((math.pi-azimuth)*width/(2*math.pi),width)
    row=len(beams)-1-np.argmin(abs(elevation[:,None]-np.asarray(beams)[None,:]),axis=1)
    return row,col

def spherical_grid(points,intensity,beams,width):
    """Nearest-return z-buffer; unknown angular bins are NOT claimed sensor drops."""
    distance=np.linalg.norm(points,axis=1); row,col=project(points,beams,width)
    col=np.rint(col).astype(int)%width
    valid=np.isfinite(distance)&(distance>0)
    index=row[valid]*width+col[valid]; src=np.flatnonzero(valid)
    order=np.argsort(distance[valid],kind='stable'); index=index[order];src=src[order]
    _,first=np.unique(index,return_index=True); dst=index[first];src=src[first]
    shape=(len(beams),width); ranges=np.zeros(shape,np.float32); values=np.zeros(shape,np.float32)
    ranges.ravel()[dst]=distance[src];values.ravel()[dst]=np.asarray(intensity)[src]
    return ranges,values,ranges>0

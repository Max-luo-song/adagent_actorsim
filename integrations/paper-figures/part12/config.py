"""Assemble and validate native training configuration without constructing CUDA models."""
import ast
from pathlib import Path
from omegaconf import OmegaConf
from .raw_lidar import RUNS
from .prepare import key

def hugsim_config(protocol):
    source=RUNS/'sources/native_hugsim'
    cfg=OmegaConf.merge(OmegaConf.load(source/'configs/gs_base.yaml'),OmegaConf.load(source/'configs'/('waymo.yaml' if protocol['dataset']=='Waymo' else 'nusc.yaml')))
    cfg.source_path=str(RUNS/'hugsim_data'/key(protocol));cfg.model_path=str(RUNS/'hugsim'/key(protocol));cfg.semantic=False
    if 'uc_opt_pos' not in cfg:cfg.uc_opt_pos=False
    for filename in ('train.py','train_ground.py'):
        tree=ast.parse((source/filename).read_text())
        for node in ast.walk(tree):
            if not isinstance(node,ast.Attribute):continue
            components=[];current=node
            while isinstance(current,ast.Attribute):components.append(current.attr);current=current.value
            if isinstance(current,ast.Name) and current.id=='cfg':
                value=cfg
                for component in reversed(components):value=value[component]
    return cfg

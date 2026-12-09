"""Scoped pre-rasterization layer selection; never edits actor tensors."""
from contextlib import contextmanager
import copy

FIELDS = ('_means', '_scales', '_quats', '_rgbs', '_opacities')

@contextmanager
def select_layers(backend, mode='all'):
    if mode not in ('all', 'background_only'):
        raise ValueError('Unknown scene_layers')
    audit = []
    if mode == 'all':
        yield audit
        return
    trainer = backend.trainer
    classes = trainer.gaussian_classes
    if not {'Background', 'RoadNodes'} <= set(classes):
        raise ValueError('Background-only rendering requires Background and RoadNodes')
    original = trainer.collect_gaussians
    owned = 'collect_gaussians' in vars(trainer)
    cached = {key: (key in vars(trainer), getattr(trainer, key, None))
              for key in ('pts_labels', 'dynamic_pts_mask', 'managed_last_point_count')}
    def collect(*args, **kwargs):
        gs, freeze = original(*args, **kwargs)
        labels = trainer.pts_labels
        count = len(labels)
        if any(len(getattr(gs, key)) != count for key in FIELDS) or len(freeze) != count:
            raise ValueError('Gaussian fields/labels/freeze mask are misaligned')
        keep = (labels == classes['Background']) | (labels == classes['RoadNodes'])
        kept = int(keep.sum().item())
        if not kept:
            raise ValueError('No static Gaussians remain')
        selected = copy.copy(gs)
        for key in FIELDS:
            setattr(selected, key, getattr(gs, key)[keep])
        trainer.pts_labels = labels[keep]
        dynamic = getattr(trainer, 'dynamic_pts_mask', None)
        if dynamic is not None:
            if len(dynamic) != count:
                raise ValueError('Dynamic mask is misaligned')
            trainer.dynamic_pts_mask = dynamic[keep]
        trainer.managed_last_point_count = 0
        audit.append(dict(input_points=count, kept_points=kept, excluded_points=count-kept,
                          retained_classes=['Background', 'RoadNodes'], filtering='before_rasterization'))
        return selected, freeze[keep]
    trainer.collect_gaussians = collect
    try:
        yield audit
    finally:
        if owned:
            trainer.collect_gaussians = original
        else:
            del trainer.collect_gaussians
        for key, (existed, value) in cached.items():
            if existed:
                setattr(trainer, key, value)
            elif key in vars(trainer):
                delattr(trainer, key)

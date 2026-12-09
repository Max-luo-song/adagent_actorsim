"""Scoped diagnostic rasterization options, never applied to native cameras."""
from contextlib import contextmanager
import math


def matched_angular_eps(cube_resolution,native_focal,reference_eps=.3):
    if type(cube_resolution) is not int or cube_resolution<=0 or not math.isfinite(native_focal) or native_focal<=0 or not math.isfinite(reference_eps) or reference_eps<=0:
        raise ValueError('Invalid focal/epsilon configuration')
    return reference_eps*(cube_resolution/2/native_focal)**2


@contextmanager
def scan_eps_only(trainer,eps):
    if eps is None:
        yield
        return
    if not math.isfinite(eps) or eps<=0:raise ValueError('Invalid diagnostic scan eps2d')
    original=trainer.render_gaussians
    owned='render_gaussians' in vars(trainer)
    def render(*args,**kwargs):
        if 'eps2d' in kwargs:raise ValueError('Conflicting explicit eps2d')
        return original(*args,**dict(kwargs,eps2d=eps))
    trainer.render_gaussians=render
    try:yield
    finally:
        if owned:trainer.render_gaussians=original
        else:del trainer.render_gaussians

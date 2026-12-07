"""
GUNDAM/ROOT-backed implementation of the likelihood-sampler interface
described in gunflows.likelihood_sampler.base. This is the only place in
gunflows that imports GUNDAM/ROOT, and only when the backend is used
(`sampler_target: gunflows.backends.gundam.LikelihoodSampler`); importing
gunflows or gunflows.backends.gundam itself needs neither.
"""
__all__ = ["LikelihoodSampler"]


def __getattr__(name):
    if name == "LikelihoodSampler":
        from .likelihoodSampler import LikelihoodSampler
        return LikelihoodSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

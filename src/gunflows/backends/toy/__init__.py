"""
Title : ToyLLH package
Author: Mathias El Baz
Date  : 2026-07-02

ToyLLH: a GUNDAM-free likelihood-sampler backend implementing
gunflows.likelihood_sampler.base.LikelihoodSamplerProtocol, demonstrating
that gunflows works with any likelihood, not just GUNDAM. See likelihood.py.
"""

from .likelihood import ToyLLH

__all__ = ["ToyLLH"]

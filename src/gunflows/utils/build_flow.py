#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Title: Flow Builders
Author: Mathias El Baz
Date: 28/01/2025
Description:
  Helpers to construct base distribution, flow blocks and the SystematicFlow.
"""
from typing import Sequence
import torch
import normflows as nf

from gunflows.flows.systematic_flow import SystematicFlow


def build_base(dim: int, mixture_base: str | None = None, n_modes: int | None = None):
    """Standard normal base, or a Gaussian mixture (one component per posterior mode): from the npz `mixture_base`, or with
    `n_modes` components of the right shape only, to be filled by load_state_dict."""
    if mixture_base is not None or n_modes is not None:
        from gunflows.mixture_base import MixtureBase
        return MixtureBase(mixture_base) if mixture_base is not None else MixtureBase(n_modes=n_modes, dim=dim)
    return nf.distributions.DiagGaussian(dim, trainable=False)


def build_flow_layers(
    nflows: int,
    dim_spline: int,
    hidden: int,
    nlayers: int,
    nbins: int,
    tail_bounds: torch.Tensor,
    n_context: int,
) -> Sequence[nf.flows.Flow]:
    return [
        nf.flows.AutoregressiveRationalQuadraticSpline(
            dim_spline,
            nlayers,
            hidden,
            num_context_channels=n_context,
            num_bins=nbins,
            tail_bound=tail_bounds,
            permute_mask=True,
        )
        for _ in range(nflows)
    ]


def build_model_from_meta(meta: dict, phase_space_dim, mean, cov, n_modes: int | None = None):
    """The flow described by a sampler checkpoint's .json (the model configuration), around the standardisation (mean, cov) it
    was trained with, on the CPU; its weights come from the checkpoint (load_state_dict). n_modes: number of components of a
    mixture base (from the checkpoint's q0.mu), None for the standard normal base. Used by the sampler workers and the inference."""
    total_dim = int(meta["total_dim"])
    dim_spline = int(meta["dim_spline"])
    base = build_base(total_dim, n_modes=n_modes)   # mixture base: its shape from the checkpoint, its values loaded with it
    tail_bounds = torch.ones(dim_spline) * float(meta["tail_bound"])
    flows = build_flow_layers(int(meta["nflows"]), dim_spline, int(meta["hidden"]), int(meta["nlayers"]), int(meta["nbins"]),
                              tail_bounds, n_context=(total_dim - dim_spline))

    cov_t = torch.as_tensor(cov, dtype=torch.float32)
    mean_t = torch.as_tensor(mean, dtype=torch.float32)
    std_t = torch.sqrt(torch.diag(cov_t))
    Dinv = torch.diag(1.0 / std_t)
    S = Dinv @ cov_t @ Dinv
    chol = torch.linalg.cholesky(S + 1e-6 * torch.eye(S.shape[0], dtype=S.dtype))

    class TargetShim: pass
    t = TargetShim()
    t.list_dim_conditionnal = [i for i in range(total_dim) if i not in phase_space_dim]
    t.phase_space_dim = phase_space_dim
    t.cholesky = chol
    t.std_per_dim = std_t
    t.mean = mean_t
    t.cov = S
    t.true_cov = S

    # Built on the CPU, to avoid temporary GPU allocations (many sampler processes)
    return build_model(base, flows, t, bool(meta.get("context_transform", True)), bool(meta.get("freeze_covflow", True)),
                       int(meta.get("n_context_flows", 12)), int(meta.get("n_hidden_layers", 2)), int(meta.get("hidden_dim", 64)),
                       device=torch.device("cpu"))


def build_model(
    base,
    flows,
    target,
    context_transform: bool = True,
    freeze_covflow: bool = False,
    n_context_flows: int = 12,
    n_hidden_layers: int = 2,
    hidden_dim: int = 64,
    device=None,
) -> SystematicFlow:
    # Pass an explicit device to SystematicFlow so callers can control where the
    # model is instantiated (important to avoid allocating temporarily on GPU).
    model = SystematicFlow(
        base,
        flows,
        target,
        context_transform=context_transform,
        freeze_covflow=freeze_covflow,
        n_context_flows=n_context_flows,
        n_hidden_layers=n_hidden_layers,
        hidden_dim=hidden_dim,
        device=device,
    )
    return model

"""Use a trained flow: load it, draw parameter sets with their density, evaluate the density at given points, and judge it
against the exact likelihood (useful draws, heaviness of the large-weight tail). Port of GuNFlows_review studies/common.py
(load_flow, sample_flow, log_q) and studies/scale/pipeline/scale_check.py (the check).

    from gunflows.inference import load_run, check_report
    flow = load_run("<run>")                          # a run folder: summary.json, inputs/, flow/training_<tag>/
    theta, log_q = flow.sample(10_000, seed=0)        # GUNDAM parameter values, log density of the flow at them
    log_q = flow.log_prob(theta)
    nll = [likelihood.inject_params_and_compute_likelihood(list(t), extend_continue=False)[0] for t in theta]
    report = check_report(theta, log_q, nll)          # useful draws, k-hat, wasted share, ... (as the scale study's check)

The flow works in standardised coordinates x = (u - mean) / std, where u is theta with the bounded parameters mapped to an
unbounded coordinate (gunflows.reparam). log_q here is the density in theta itself: the flow's density in x, minus
sum(log std), minus log|dtheta/du|. The flow's own offset log_norm (learned so that log q + log_norm follows -log L) is
flow.log_norm; no result of check_report depends on it.

Standardisation (mean, std): not in the checkpoint. It is the sampler workers' starting Gaussian, rebuilt exactly as the
workers did (likelihood_sampler.nf_llh_sampler.reference_gaussian): the npz `start_gaussian` (a run's inputs/init/mix.npz)
mapped to u, in float32.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from gunflows.likelihood_sampler.nf_llh_sampler import reference_gaussian
from gunflows.reparam import Reparam
from gunflows.utils.build_flow import build_model_from_meta


class TrainedFlow:
    """A trained flow with its standardisation and bounded coordinates. Arrays in and out are numpy float64."""

    def __init__(self, model, mean, cov, phase_space_dim, reparam=(), checkpoint=None, device="cpu"):
        self.model = model.to(device).eval()
        self.device = device
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.sqrt(torch.diag(torch.as_tensor(cov, dtype=torch.float32)))
        self.phase_space_dim = list(phase_space_dim)
        self.context_dim = [i for i in range(len(self.mean)) if i not in set(self.phase_space_dim)]
        self.reparam = Reparam(reparam)
        self.checkpoint = checkpoint
        self.log_norm = float(model.log_norm)
        self._sum_log_std = float(torch.log(self.std.double()).sum())

    @torch.no_grad()
    def sample(self, n: int, seed: int | None = None, chunk: int = 32768):
        """n draws: theta (n, D) and log q(theta) (n,)."""
        if seed is not None:
            torch.manual_seed(seed)
        xs, lqs = [], []
        for k in range(0, n, chunk):
            x, lq = self.model.sample(min(chunk, n - k))
            xs.append(x.cpu()); lqs.append(lq.cpu())
        x, lq = torch.cat(xs), torch.cat(lqs)
        u = (x * self.std + self.mean).numpy().astype(np.float64)
        lq = lq.numpy().astype(np.float64) - self._sum_log_std - self.reparam.log_jac(u)
        return self.reparam.to_theta(u), lq

    @torch.no_grad()
    def log_prob(self, theta, chunk: int = 32768) -> np.ndarray:
        """log q at parameter values theta (n, D)."""
        u = self.reparam.to_u(np.atleast_2d(np.asarray(theta, dtype=np.float64)))
        out = []
        for k in range(0, len(u), chunk):
            x = (torch.as_tensor(u[k:k + chunk], dtype=torch.float32) - self.mean) / self.std
            x = x.to(self.device)
            out.append(self.model.log_prob(x[:, self.phase_space_dim], x[:, self.context_dim]).cpu())
        return torch.cat(out).numpy().astype(np.float64) - self._sum_log_std - self.reparam.log_jac(u)


def _phase_space_dim(training: Path):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(training / ".hydra/config.yaml")
    cfg = cfg.experiment if "experiment" in cfg else cfg
    return [int(i) for i in cfg.dataset.phase_space_dim]


def load_training(training, epoch: int | None = None, start_gaussian=None, mean=None, cov=None, device: str = "cpu") -> TrainedFlow:
    """A training folder (.hydra/config.yaml, checkpoints/sampler_epoch<N>.pt and .json, reparam.json); epoch None: the last
    sampler checkpoint. Standardisation: `start_gaussian` (npz with mean, cov, as the training's dataset.start_gaussian), or
    `mean` and `cov` given directly (the backend's post-fit for a training without a starting Gaussian)."""
    tf = Path(training)
    ckpts = sorted((tf / "checkpoints").glob("sampler_epoch*.pt"), key=lambda p: int(p.stem.removeprefix("sampler_epoch")))
    ckpt = tf / f"checkpoints/sampler_epoch{epoch:05d}.pt" if epoch is not None else ckpts[-1]
    meta = json.loads(ckpt.with_suffix(".json").read_text())
    rp = json.loads((tf / "reparam.json").read_text()) if (tf / "reparam.json").exists() else []
    if start_gaussian is None and mean is None:
        raise ValueError("give start_gaussian (npz with mean, cov) or mean and cov: the standardisation the flow was trained with")
    m, c = reference_gaussian(mean if mean is not None else [], cov if cov is not None else [], start_gaussian, rp)
    state = torch.load(ckpt, map_location="cpu")
    model = build_model_from_meta(meta, _phase_space_dim(tf), m, c, n_modes=state["q0.mu"].shape[0] if "q0.mu" in state else None)
    model.load_state_dict(state, strict=True)
    return TrainedFlow(model, m, c, _phase_space_dim(tf), rp, checkpoint=str(ckpt), device=device)


def load_run(run, epoch: int | None = None, device: str = "cpu") -> TrainedFlow:
    """A run folder (summary.json, inputs/init/mix.npz, flow/training_<tag>/): its published flow, i.e. summary.json's
    flow.tag at flow.epochs (the checkpoint the run's check used), or another epoch of that training."""
    run = Path(run)
    s = json.loads((run / "summary.json").read_text())["flow"]
    return load_training(run / "flow" / f"training_{s['tag']}", epoch if epoch is not None else int(s["epochs"]),
                         start_gaussian=str(run / "inputs/init/mix.npz"), device=device)


def check_report(theta, log_q, nll, island_index: int | None = None, seed: int = 0) -> dict:
    """The scale study's check of exactly weighted draws (studies/scale/pipeline/scale_check.py, same arithmetic):
    log weights -nll - log_q over the draws inside the bounds (nll > 0); useful draws n_eff with the largest weights
    Pareto-smoothed and raw; Pareto k-hat of the largest weights; island mass (weighted share with theta[island_index] < 0)
    with a bootstrap error; wasted share (log weight 15 below the median); bulk range (5-95 % of the log weights)."""
    from scipy.stats import genpareto
    th, lq, nll = np.asarray(theta, np.float64), np.asarray(log_q, np.float64), np.asarray(nll, np.float64)
    ok = nll > 0; lw = (-nll - lq)[ok]; X = th[ok]
    w = np.exp(lw - lw.max()); n = len(w); M = int(min(0.2 * n, 3 * np.sqrt(n))); o = np.argsort(w); thr = w[o[-M - 1]]
    k, _, sig = genpareto.fit(w[o[-M:]] - thr, floc=0); ws = w.copy()
    ws[o[-M:]] = np.minimum(genpareto.ppf((np.arange(1, M + 1) - 0.5) / M, k, loc=0, scale=sig) + thr, w.max())
    neg = X[:, island_index] < 0 if island_index is not None else np.zeros(len(X), bool); rng = np.random.default_rng(seed)
    boot = []
    for _ in range(400):
        i = rng.integers(0, n, n)
        boot.append((ws[i] * neg[i]).sum() / ws[i].sum())
    q = np.quantile(lw, [0.05, 0.95])
    return {"draws": len(th), "outside_bounds": int((~ok).sum()), "useful": float(ws.sum() ** 2 / (ws ** 2).sum()),
            "useful_raw": float(w.sum() ** 2 / (w ** 2).sum()), "k_hat": float(k),
            "island_mass": float((ws * neg).sum() / ws.sum()), "island_mass_error": float(np.std(boot)),
            "island_mass_flow": float(neg.mean()), "wasted": float(np.mean(lw < np.median(lw) - 15)), "bulk_range": float(q[1] - q[0])}

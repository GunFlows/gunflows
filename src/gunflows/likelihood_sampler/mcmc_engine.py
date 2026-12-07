#!/usr/bin/env python3
"""
Title : mcmc_engine
Author: Mathias El Baz
Date  : 2026-07-02

Generic parallel MCMC engine over any likelihood-sampler backend (see base.py
for the required interface). Resolves the concrete backend at runtime from
`cfg.likelihood.sampler_target` -- this module never imports one by name.

Two modes (set via config ``mode``):

  parallel_tempering  (default)
                N workers at temperatures beta_1=1 > beta_2 > ... > beta_n run
                in parallel. Hot chains explore; the cold chain (beta=1)
                samples the target. Swaps attempted every swap_interval steps.
                Restartable (the scale study's runner): save_dir holds state.pkl
                (everything needed to continue) and chunk_NNNNN.npz (production
                steps); a new run with the same save_dir continues the chain, and
                a resumed chain is the same as an uninterrupted one. Also: GPU
                likelihood (device: gpu), parameters held fixed in the fit,
                proposal_cov, init_spread, start_point, mirror jumps between the
                islands of a bimodal parameter, a wall-time stop. See _run_pt.

  independent   N chains run fully in parallel with different seeds, then
                merged. Zero communication; wall-clock ~= 1 chain.

Both modes use Cholesky-preconditioned proposals:
    x' = x + sigma * L @ z,   z ~ N(0,I),   L = chol(postfit_cov)
with per-chain Robbins-Monro scale adaptation (targeting 23.4% acceptance)
during burn-in, then a frozen scale for production.

Corner plots are saved every plot_every steps (parameter space, KS-ranked
most non-Gaussian dims, MCMC histogram vs postfit Gaussian overlay).

SLURM:  cpus-per-task = n_chains * threads_per_chain
"""
from __future__ import annotations

import os
import pickle
import time
import multiprocessing as mp

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
from scipy.special import erf
from omegaconf import DictConfig, OmegaConf

from .base import pushd, resolve_target

MCMC_COLOR  = "#2ca02c"
GAUSS_COLOR = "#d62728"


def _make_sampler(llh_cfg, **extra):
    """The backend of cfg.likelihood; extra (and likelihood.kwargs) go to its constructor, e.g. gpu=True."""
    LikelihoodSampler = resolve_target(str(llh_cfg.sampler_target))
    cwd = llh_cfg.get("cwd", None)
    with pushd(cwd or os.path.dirname(str(llh_cfg.config))):
        return LikelihoodSampler(
            config_file=str(llh_cfg.config),
            override_files=list(llh_cfg.get("overrides", []) or []),
            data_is_asimov=bool(llh_cfg.get("asimov", False)),
            threads=int(llh_cfg.get("threads_per_chain", 1)),
            **dict(llh_cfg.get("kwargs", None) or {}), **extra,
        )


def _propose(L: np.ndarray, current: np.ndarray, scale: float,
             rng: np.random.Generator) -> np.ndarray:
    return current + scale * (L @ rng.standard_normal(len(current)))


def _rm_update(log_s: float, step: int, accepted: bool, target: float,
               rate: float, lag: float, exp_: float) -> float:
    gamma = rate / (step + lag) ** exp_
    return log_s + gamma * (float(accepted) - target)


def _geom_temperatures(n: int, beta_min: float) -> list[float]:
    if n == 1:
        return [1.0]
    ratio = (beta_min / 1.0) ** (1.0 / (n - 1))
    return [ratio ** i for i in range(n)]


def _short_name(s: str) -> str:
    """Strip long prefix paths from parameter names for plot labels."""
    return s.split("/")[-1] if "/" in s else s


def _resolve_out(cfg: DictConfig, base_dir: str) -> str:
    out_parent = str(cfg.save_dir) if cfg.get("save_dir", None) else base_dir
    os.makedirs(out_parent, exist_ok=True)
    return os.path.join(out_parent, str(cfg.out_file))



def _ks_score(z_col: np.ndarray) -> float:
    ok = np.isfinite(z_col)
    if not ok.any():
        return 0.0
    zs = np.sort(z_col[ok])
    n  = len(zs)
    cdf_emp  = np.arange(1, n + 1) / n
    cdf_norm = 0.5 * (1.0 + erf(zs / np.sqrt(2.0)))
    return float(np.max(np.abs(cdf_emp - cdf_norm)))


def plot_corner(
    chain: np.ndarray,
    mean: np.ndarray,
    cov: np.ndarray,
    par_names: list[str],
    step: int,
    out_path: str,
    n_params: int = 10,
    bins: int = 50,
    xsec_only: bool = False,
) -> None:
    """
    Parameter corner plot.
    If xsec_only=True, restricts to cross-section (Non-Linear) parameters and
    shows all of them (KS-ranked within that subset).
    Otherwise shows the top n_params dims by KS score across all parameters.
    Diagonal  : MCMC histogram (green) + postfit Gaussian (dashed red).
    Off-diag  : 2D histogram of MCMC samples (log colour scale).
    Saved to out_path (png, overwritten each call).
    """
    std = np.sqrt(np.clip(np.diag(cov), 1e-14, None))
    z   = (chain - mean) / std

    ks  = np.array([_ks_score(z[:, i]) for i in range(z.shape[1])])

    if xsec_only:
        xsec_idx = [i for i, name in enumerate(par_names) if "Non-Linear" in str(name)]
        if not xsec_idx:
            print("  WARNING: no Non-Linear parameters found, falling back to all params", flush=True)
            xsec_idx = list(range(len(par_names)))
        ks_xsec = ks[xsec_idx]
        sel = [xsec_idx[i] for i in np.argsort(-ks_xsec)]
    else:
        sel = list(np.argsort(-ks)[:n_params])
    n   = len(sel)

    ss   = chain[:, sel]
    ms   = mean[sel]
    sts  = std[sel]
    labs = [_short_name(par_names[i]) if i < len(par_names) else f"par {i}"
            for i in sel]

    cell = 2.8
    fig, axes = plt.subplots(n, n, figsize=(n * cell, n * cell))
    if n == 1:
        axes = np.array([[axes]])

    for row in range(n):
        for col in range(n):
            ax = axes[row, col]
            if col > row:
                ax.axis("off")
                continue

            if row == col:
                x  = ss[:, row]
                ok = np.isfinite(x)
                rng_lo = ms[row] - 4 * sts[row]
                rng_hi = ms[row] + 4 * sts[row]
                ax.hist(x[ok], bins=bins, range=(rng_lo, rng_hi), density=True,
                        histtype="stepfilled", alpha=0.4, color=MCMC_COLOR)
                ax.hist(x[ok], bins=bins, range=(rng_lo, rng_hi), density=True,
                        histtype="step", linewidth=1.2, color=MCMC_COLOR)
                xs = np.linspace(rng_lo, rng_hi, 300)
                ax.plot(xs,
                        np.exp(-0.5 * ((xs - ms[row]) / sts[row]) ** 2)
                        / (sts[row] * np.sqrt(2 * np.pi)),
                        color=GAUSS_COLOR, linewidth=1.3, linestyle="--")
            else:
                x, y = ss[:, col], ss[:, row]
                ok   = np.isfinite(x) & np.isfinite(y)
                ax.hist2d(x[ok], y[ok], bins=40, norm=LogNorm(), cmap="viridis")

            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
            ax.tick_params(which="both", top=False, right=False, length=4, width=1.0)
            if row < n - 1:
                ax.tick_params(labelbottom=False, bottom=True)
            else:
                ax.set_xlabel(labs[col], fontsize=8, labelpad=6)
                ax.tick_params(labelsize=7)
            if col == 0 and row > 0:
                ax.set_ylabel(labs[row], fontsize=8, labelpad=6)
                ax.tick_params(labelsize=7)
            else:
                ax.tick_params(labelleft=False, left=True)

    subset_label = "xsec (Non-Linear) params" if xsec_only else f"top {n} dims by KS"
    fig.suptitle(
        f"MCMC vs postfit Gaussian — {step:,} steps  "
        f"({subset_label},  green=MCMC  red--=Gaussian)",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  corner → {out_path}", flush=True)



def _worker(rank: int,
            cfg_dict: dict,
            beta: float,
            seed: int,
            out_path: str):
    """
    Owns one likelihood-sampler backend and runs one whole chain (independent mode).
    """
    cfg = OmegaConf.create(cfg_dict)

    n_thr = int(cfg.likelihood.get("threads_per_chain", 1))
    os.environ["OMP_NUM_THREADS"] = str(n_thr)

    sampler = _make_sampler(cfg.likelihood)

    current   = np.asarray(sampler.postfit_parameter_values, dtype=float)
    mean_init = current.copy()          # best-fit = Gaussian mean
    current_nll, _, _ = sampler.inject_params_and_compute_likelihood(
        current, extend_continue=False)
    if current_nll == -1:
        raise RuntimeError(f"[rank {rank}] best-fit outside domain.")

    cov = np.asarray(sampler.postfit_covariance_matrix, dtype=float)
    L   = np.linalg.cholesky(cov)
    par_names   = sampler.get_parameter_names()
    bestfit_nll = float(sampler.likelihood_at_bestfit)

    print(f"[rank {rank}] ready  dim={len(current)}  NLL={current_nll:.4f}",
          flush=True)

    target_acc = float(cfg.get("target_acceptance", 0.234))
    rm_rate    = float(cfg.get("adapt_rate",     1.0))
    rm_lag     = float(cfg.get("adapt_lag",    100.0))
    rm_exp     = float(cfg.get("adapt_exponent", 0.6))
    burn_in    = int(cfg.burn_in)
    n_steps    = int(cfg.n_steps)
    plot_every = int(cfg.get("plot_every", 10000))
    log_scale  = np.log(float(cfg.get("initial_scale", 1.0)))

    def run_steps(n: int, rng: np.random.Generator, phase: str, step_offset: int):
        nonlocal current, current_nll, log_scale
        chain_, nlls_, n_acc_ = [], [], 0
        for k in range(n):
            scale    = np.exp(log_scale)
            proposal = _propose(L, current, scale, rng)
            nll_p, _, _ = sampler.inject_params_and_compute_likelihood(
                proposal, extend_continue=False)
            accepted = False
            if nll_p != -1:
                if rng.random() < np.exp(min(0.0, beta * (current_nll - nll_p))):
                    current     = proposal
                    current_nll = nll_p
                    accepted    = True
            if phase == "burn":
                log_scale = _rm_update(log_scale, step_offset + k, accepted,
                                       target_acc, rm_rate, rm_lag, rm_exp)
            chain_.append(current.copy())
            nlls_.append(current_nll)
            n_acc_ += int(accepted)
        return chain_, nlls_, n_acc_

    out_dir = os.path.dirname(out_path)
    plots_dir = os.path.join(out_dir, f"plots_rank{rank:02d}")
    os.makedirs(plots_dir, exist_ok=True)

    rng = np.random.default_rng(seed)

    if burn_in > 0:
        _, _, n_acc_b = run_steps(burn_in, rng, "burn", 0)
        print(f"[rank {rank}] burn-in done  acc={n_acc_b/burn_in:.3f}"
              f"  scale={np.exp(log_scale):.4f}", flush=True)

    chain_arr = np.zeros((n_steps, len(current)))
    nlls_arr  = np.zeros(n_steps)
    n_acc_p   = 0
    step = 0
    while step < n_steps:
        batch = min(plot_every, n_steps - step)
        c_, n_, a_ = run_steps(batch, rng, "prod", 0)
        chain_arr[step:step+batch] = c_
        nlls_arr[step:step+batch]  = n_
        n_acc_p += a_
        step    += batch
        print(f"[rank {rank}] prod {step}/{n_steps}"
              f"  NLL={current_nll:.4f}  acc={n_acc_p/step:.3f}", flush=True)
        plot_corner(
            chain_arr[:step], mean_init, cov, par_names, step,
            os.path.join(plots_dir, f"corner_{step:07d}.png"),
            xsec_only=bool(cfg_dict.get("xsec_only", False)),
        )

    np.savez(out_path, chain=chain_arr, nll=nlls_arr,
             par_names=np.array(par_names), bestfit_nll=bestfit_nll,
             final_scale=float(np.exp(log_scale)),
             acceptance_rate=float(n_acc_p / n_steps))
    print(f"[rank {rank}] saved → {out_path}", flush=True)
    return


def _mirrors(cfg) -> tuple[np.ndarray, np.ndarray, float]:
    """Mirror axes (indices, mirror points) and the jump probability; no axes when mirrors is empty/"none" or mirror_prob is 0."""
    text, prob = str(cfg.get("mirrors", None) or "none").strip(), float(cfg.get("mirror_prob", 0.0) or 0.0)
    if text == "none" or prob <= 0:
        return np.zeros(0, int), np.zeros(0), 0.0
    ax = [(int(a), float(b)) for a, b in (t.split(":") for t in text.split(";") if t.strip())]
    return np.array([a for a, _ in ax], int), np.array([b for _, b in ax], float), prob


def _pt_worker(rank: int, cfg_dict: dict, beta: float, conn) -> None:
    cfg = OmegaConf.create(cfg_dict)
    os.environ["OMP_NUM_THREADS"] = str(int(cfg.likelihood.get("threads_per_chain", 1)))
    extra = {"gpu": True} if cfg.get("device", "cpu") == "gpu" else {}   # the backend's GPU switch (GUNDAM: its cache manager)
    sampler = _make_sampler(cfg.likelihood, **extra)
    current = np.asarray(sampler.postfit_parameter_values, dtype=float)
    if cfg.get("start_point", None):   # another starting point (npz with x), e.g. on the other island of a two-island dial
        current = np.asarray(np.load(str(cfg.start_point))["x"], dtype=float)
    current_nll = sampler.inject_params_and_compute_likelihood(current, extend_continue=False)[0]
    if current_nll == -1:
        raise RuntimeError(f"[rank {rank}] starting point outside the domain")
    cov = np.asarray(sampler.postfit_covariance_matrix, dtype=float)
    if cfg.get("proposal_cov", None):   # another proposal covariance (make_proposal_cov.py); the paper: the post-fit one
        cov = np.load(str(cfg.proposal_cov))["cov"]
    free = np.diag(cov) > 0   # parameters held fixed in the fit have zero rows (LikelihoodSampler) and stay at their fitted value
    L = np.zeros_like(cov)
    L[np.ix_(free, free)] = np.linalg.cholesky(cov[np.ix_(free, free)])
    log_scale = np.log(float(cfg.get("initial_scale", 1.0)))
    target, rate = float(cfg.get("target_acceptance", 0.234)), float(cfg.get("adapt_rate", 1.0))
    lag, expo = float(cfg.get("adapt_lag", 100.0)), float(cfg.get("adapt_exponent", 0.6))
    m_idx, m_pt, m_prob = _mirrors(cfg)
    conn.send(("ready", current.copy(), float(current_nll), list(sampler.get_parameter_names()),
               float(sampler.likelihood_at_bestfit), cov))

    while True:
        msg = conn.recv()
        if msg[0] == "quit":
            conn.send(("quit_ack", rank))
            return
        if msg[0] == "set":            # resume: position, -log L recomputed here, proposal scale
            current = np.asarray(msg[1], dtype=float)
            current_nll = sampler.inject_params_and_compute_likelihood(current, extend_continue=False)[0]
            log_scale = float(msg[3])
            conn.send(("set_ack", float(current_nll), float(msg[2])))
        elif msg[0] == "swap":
            current, current_nll = np.asarray(msg[1], dtype=float), float(msg[2])
            conn.send(("swap_ack", rank))
        elif msg[0] == "step":         # ("step", phase, n, seed, step_offset, keep_chain): the paper's run_steps
            _, phase, n, seed, offset, keep = msg
            rng = np.random.default_rng(seed)
            chain, nlls, n_acc, n_out, n_mp, n_ma = [], np.empty(n), 0, 0, 0, 0
            for k in range(n):
                mirror = m_prob > 0 and rng.random() < m_prob   # no extra draw when off: the same random stream as before
                if mirror:   # x_i -> 2 m - x_i along one axis: an involution with |Jacobian| 1, plain Metropolis ratio
                    a = int(rng.integers(len(m_idx)))
                    proposal = current.copy()
                    proposal[m_idx[a]] = 2 * m_pt[a] - current[m_idx[a]]
                else:
                    proposal = _propose(L, current, np.exp(log_scale), rng)
                nll_p = sampler.inject_params_and_compute_likelihood(proposal, extend_continue=False)[0]
                accepted = False
                if nll_p != -1:
                    if rng.random() < np.exp(min(0.0, beta * (current_nll - nll_p))):
                        current, current_nll, accepted = proposal, nll_p, True
                else:
                    n_out += 1
                if mirror:
                    n_mp += 1
                    n_ma += int(accepted)
                else:   # acceptance and scale adaptation of the random walk only
                    if phase == "burn":
                        log_scale = _rm_update(log_scale, offset + k, accepted, target, rate, lag, expo)
                    n_acc += int(accepted)
                if keep:
                    chain.append(current.copy())
                nlls[k] = current_nll
            conn.send(("done", current.copy(), float(current_nll), n_acc, n_out, float(log_scale),
                       np.array(chain) if keep else None, nlls, n_mp, n_ma))


def _save_atomic(path: str, write) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def _run_pt(cfg: DictConfig, base_dir: str) -> None:
    """Restartable parallel tempering (the scale study's runner, studies/scale/mcmc/gundam_mcmc.py of GuNFlows_review):
    adaptive random-walk Metropolis, proposal x' = x + s L z with L = chol(proposal covariance) over the free parameters, each
    replica's scale tuned during burn-in (Robbins-Monro) then frozen, replicas at temperatures 1 > ... > beta_min, adjacent swaps
    every swap_interval steps; an out-of-domain proposal (-log L = -1) is a rejection. Optional mirror jumps x_i -> 2 m - x_i
    along listed axes (mirrors="index:m;...", mirror_prob), exact Metropolis since the jump is its own inverse.
    save_dir: state.pkl (written after every chunk; a new run with the same save_dir continues) and chunk_NNNNN.npz (chain: cold
    replica every thin-th production step; step; nll: cold -log L every step; nll_all: every replica; that interval's acceptance,
    swap and mirror counts). A chunk every chunk_steps steps or chunk_seconds, whichever first; stops cleanly after wall_seconds."""
    t_job = time.time()
    if cfg.get("device", "cpu") not in ("gpu", "cpu"):
        raise ValueError(f"device must be gpu or cpu, not {cfg.device}")
    print(f"mcmc: device {cfg.get('device', 'cpu')}, likelihood {cfg.likelihood.sampler_target}", flush=True)
    n_chains, beta_min = int(cfg.n_chains), float(cfg.beta_min)
    swap_every, burn_in, n_steps = int(cfg.swap_interval), int(cfg.burn_in), int(cfg.n_steps)
    thin, chunk_steps = int(cfg.get("thin", 10)), int(cfg.get("chunk_steps", 50000))
    chunk_seconds, wall_seconds = float(cfg.get("chunk_seconds", 3600)), float(cfg.get("wall_seconds", 1e12))
    out = str(cfg.save_dir) if cfg.get("save_dir", None) else base_dir
    os.makedirs(out, exist_ok=True)
    state_path = os.path.join(out, "state.pkl")
    betas = list(cfg.temperatures) if cfg.get("temperatures", None) else _geom_temperatures(n_chains, beta_min)
    print(f"mcmc: {n_chains} replicas, beta {[round(b, 4) for b in betas]}, burn-in {burn_in}, production {n_steps},"
          f" swap every {swap_every}, thin {thin}, chunk {chunk_steps} steps or {chunk_seconds:.0f} s, wall {wall_seconds:.0f} s -> {out}",
          flush=True)
    m_idx, m_pt, m_prob = _mirrors(cfg)
    mirror_tag = None if m_prob == 0 else ";".join(f"{i}:{p:g}" for i, p in zip(m_idx, m_pt)) + f" p={m_prob:g}"

    st = None
    if os.path.exists(state_path):
        with open(state_path, "rb") as f:
            st = pickle.load(f)
        if st["done_prod"] >= n_steps:
            print(f"finished already ({st['done_prod']} production steps, n_steps {n_steps}); nothing to do", flush=True)
            return
        assert np.allclose(st["betas"], betas) and st["seed"] == int(cfg.seed), "state.pkl was made with other temperatures or seed"
        assert st.get("proposal_cov") == cfg.get("proposal_cov", None), "state.pkl was made with another proposal covariance"
        assert st.get("mirrors") == mirror_tag, f"state.pkl was made with mirror jumps {st.get('mirrors')}, not {mirror_tag}"

    mp.set_start_method("spawn", force=True)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    conns, workers = [], []
    for rank, beta in enumerate(betas):
        a, b = mp.Pipe(duplex=True)
        w = mp.Process(target=_pt_worker, args=(rank, cfg_dict, beta, b), daemon=True)
        w.start()
        b.close()
        conns.append(a)
        workers.append(w)
    ready = [c.recv() for c in conns]
    assert all(m[0] == "ready" for m in ready)
    par_names, bestfit_nll, cov = ready[0][3], ready[0][4], ready[0][5]
    dim = len(par_names)
    print(f"all {n_chains} replicas ready after {time.time() - t_job:.0f} s, dim {dim}, -log L at best fit {ready[0][2]:.6f}"
          f" (file 2(-log L) {bestfit_nll:.6f})", flush=True)
    if m_prob > 0:
        assert m_idx.max() < dim, f"mirror axis {m_idx.max()} beyond the {dim} parameters"
        print(f"mirror jumps with probability {m_prob:g} per step along {[(int(i), par_names[i], float(p)) for i, p in zip(m_idx, m_pt)]}",
              flush=True)

    if st is None:
        rng = np.random.default_rng(int(cfg.seed))
        st = dict(betas=list(betas), seed=int(cfg.seed), n_steps=n_steps, par_names=par_names, bestfit_nll=bestfit_nll,
                  x=[m[1] for m in ready], nll=[m[2] for m in ready], log_scale=[np.log(float(cfg.initial_scale))] * n_chains,
                  done_burn=0, done_prod=0, chunk=0, acc=np.zeros(n_chains, int), out=np.zeros(n_chains, int),
                  acc_burn=np.zeros(n_chains, int), swap_prop=np.zeros(n_chains - 1, int), swap_acc=np.zeros(n_chains - 1, int),
                  prod_seconds=0.0, jobs=[], proposal_cov=cfg.get("proposal_cov", None), mirrors=mirror_tag)
        spread = float(cfg.get("init_spread", 0.0) or 0.0)
        if spread > 0:   # random start: each replica at best fit + init_spread * L z (L = chol of the proposal covariance), redrawn if out of domain
            free = np.diag(cov) > 0
            L0 = np.zeros_like(cov)
            L0[np.ix_(free, free)] = np.linalg.cholesky(cov[np.ix_(free, free)])
            for r, c in enumerate(conns):
                for attempt in range(1000):
                    x0 = np.asarray(st["x"][r], dtype=float) + spread * (L0 @ rng.standard_normal(dim))
                    c.send(("set", x0, np.nan, st["log_scale"][r]))
                    m = c.recv()
                    assert m[0] == "set_ack"
                    if m[1] != -1:
                        break
                else:
                    raise RuntimeError(f"replica {r}: no random start inside the domain in 1000 draws (init_spread {spread})")
                st["x"][r], st["nll"][r] = x0, float(m[1])
                print(f"random start: replica {r} at best fit + {spread} x N(0, cov) after {attempt + 1} draw(s), -log L {m[1]:.4f}"
                      f" (best fit {ready[r][2]:.4f})", flush=True)
        st["init_spread"] = spread
        st["x0"] = [np.array(x) for x in st["x"]]
    else:
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng"]
        assert st["par_names"] == par_names, "parameter list differs from state.pkl"
        for r, c in enumerate(conns):
            c.send(("set", st["x"][r], st["nll"][r], st["log_scale"][r]))
        for r, c in enumerate(conns):
            m = c.recv()
            assert m[0] == "set_ack"
            print(f"resume: replica {r} -log L recomputed {m[1]:.8f} stored {m[2]:.8f} (diff {m[1] - m[2]:.2e})", flush=True)
            if abs(m[1] - m[2]) > 1e-6 * max(1.0, abs(m[2])):
                raise RuntimeError("the likelihood does not reproduce the stored state")
            st["nll"][r] = m[1]
        print(f"resume from burn-in {st['done_burn']}/{burn_in}, production {st['done_prod']}/{n_steps}, chunk {st['chunk']}", flush=True)
    st["n_steps"] = n_steps
    for k in ("mirror_prop_burn", "mirror_acc_burn", "mirror_prop", "mirror_acc"):   # mirror-jump counters (absent in older states)
        st.setdefault(k, np.zeros(n_chains, int))
    st["jobs"].append(os.environ.get("SLURM_JOB_ID", "local"))

    def save_state():
        st["rng"] = rng.bit_generator.state
        _save_atomic(state_path, lambda f: pickle.dump(st, f))

    def step(phase: str, n: int, offset: int):
        for r, c in enumerate(conns):
            c.send(("step", phase, n, int(rng.integers(0, 2**31)), offset, phase == "prod" and r == 0))
        res = [c.recv() for c in conns]
        for r, m in enumerate(res):
            assert m[0] == "done"
            st["x"][r], st["nll"][r], st["log_scale"][r] = m[1], m[2], m[5]
        return res

    def swaps():
        pairs = list(range(n_chains - 1))
        rng.shuffle(pairs)
        for i in pairs:
            j = i + 1
            st["swap_prop"][i] += 1
            if np.log(rng.random() + 1e-300) < (betas[i] - betas[j]) * (st["nll"][i] - st["nll"][j]):
                st["swap_acc"][i] += 1
                st["x"][i], st["x"][j] = st["x"][j].copy(), st["x"][i].copy()
                st["nll"][i], st["nll"][j] = st["nll"][j], st["nll"][i]
                for idx in (i, j):
                    conns[idx].send(("swap", st["x"][idx].copy(), st["nll"][idx]))
                for idx in (i, j):
                    assert conns[idx].recv()[0] == "swap_ack"

    def out_of_time():
        return time.time() - t_job > wall_seconds

    # burn-in (adaptation), as the paper: the swap counters include it
    t0, stopped = time.time(), False
    while st["done_burn"] < burn_in:
        n = min(swap_every, burn_in - st["done_burn"])
        res = step("burn", n, st["done_burn"])
        swaps()
        st["acc_burn"] += np.array([m[3] for m in res])
        st["mirror_prop_burn"] += np.array([m[8] for m in res])
        st["mirror_acc_burn"] += np.array([m[9] for m in res])
        st["done_burn"] += n
        if st["done_burn"] % 2000 == 0 or st["done_burn"] == burn_in:
            mtxt = (f"  mirror {np.round(st['mirror_acc_burn'] / np.maximum(st['mirror_prop_burn'], 1), 3)} of {st['mirror_prop_burn']}"
                    if m_prob > 0 else "")
            print(f"  burn-in {st['done_burn']}/{burn_in}  {st['done_burn'] / (time.time() - t0):.1f} steps/s"
                  f"  acc {np.round(st['acc_burn'] / np.maximum(st['done_burn'] - st['mirror_prop_burn'], 1), 3)}{mtxt}"
                  f"  scale {np.round(np.exp(st['log_scale']), 4)}  -log L {np.round(st['nll'], 2)}  swaps {st['swap_acc']}/{st['swap_prop']}", flush=True)
        if out_of_time():
            print("wall time reached during burn-in", flush=True)
            stopped = True
            break
    save_state()

    # production, chunked
    chain, rows, nll_c, nll_all = [], [], [], []
    acc_c, out_c, sw_p0, sw_a0 = np.zeros(n_chains, int), np.zeros(n_chains, int), st["swap_prop"].copy(), st["swap_acc"].copy()
    mp_c, ma_c = np.zeros(n_chains, int), np.zeros(n_chains, int)
    t_chunk, start = time.time(), st["done_prod"]
    while not stopped and st["done_prod"] < n_steps:
        n = min(swap_every, n_steps - st["done_prod"])
        res = step("prod", n, 0)
        swaps()
        keep = [k for k in range(n) if (st["done_prod"] + k) % thin == 0]
        chain.append(res[0][6][keep])
        rows.append(st["done_prod"] + np.array(keep, int))
        nll_c.append(res[0][7])
        nll_all.append(np.stack([m[7] for m in res], axis=1))
        acc_c += np.array([m[3] for m in res])
        out_c += np.array([m[4] for m in res])
        mp_c += np.array([m[8] for m in res])
        ma_c += np.array([m[9] for m in res])
        st["done_prod"] += n
        done_chunk = st["done_prod"] - start
        if done_chunk >= chunk_steps or time.time() - t_chunk >= chunk_seconds or st["done_prod"] >= n_steps or out_of_time():
            dt = time.time() - t_chunk
            st["acc"] += acc_c
            st["out"] += out_c
            st["mirror_prop"] += mp_c
            st["mirror_acc"] += ma_c
            st["prod_seconds"] += dt
            path = os.path.join(out, f"chunk_{st['chunk']:05d}.npz")
            arrays = dict(chain=np.concatenate(chain), step=np.concatenate(rows), nll=np.concatenate(nll_c),
                          nll_all=np.concatenate(nll_all), acc=acc_c, out=out_c, n=done_chunk, seconds=dt,
                          swap_prop=st["swap_prop"] - sw_p0, swap_acc=st["swap_acc"] - sw_a0, scale=np.exp(st["log_scale"]),
                          betas=np.array(betas), mirror_prop=mp_c, mirror_acc=ma_c)
            _save_atomic(path, lambda f: np.savez(f, **arrays))
            st["chunk"] += 1
            save_state()
            sw = (st["swap_acc"] - sw_a0) / np.maximum(st["swap_prop"] - sw_p0, 1)
            mtxt = f"  mirror acc {np.round(ma_c / np.maximum(mp_c, 1), 3)} of {mp_c}" if m_prob > 0 else ""
            print(f"  chunk {st['chunk'] - 1}: production {st['done_prod']}/{n_steps}  {done_chunk / dt:.1f} steps/s"
                  f"  acc {np.round(acc_c / np.maximum(done_chunk - mp_c, 1), 3)}{mtxt}"
                  f"  out of domain {np.round(out_c / done_chunk, 4)}  swap acc {np.round(sw, 3)}  cold -log L {st['nll'][0]:.3f} -> {path}", flush=True)
            chain, rows, nll_c, nll_all = [], [], [], []
            acc_c, out_c, sw_p0, sw_a0 = np.zeros(n_chains, int), np.zeros(n_chains, int), st["swap_prop"].copy(), st["swap_acc"].copy()
            mp_c, ma_c = np.zeros(n_chains, int), np.zeros(n_chains, int)
            t_chunk, start = time.time(), st["done_prod"]
            if out_of_time():
                print("wall time reached; state saved", flush=True)
                break

    for c in conns:
        c.send(("quit",))
    for c in conns:
        c.recv()
    for w in workers:
        w.join(timeout=30)
    print(f"job done after {time.time() - t_job:.0f} s: production {st['done_prod']}/{n_steps}, cold acceptance {st['acc'][0] / max(st['done_prod'] - st['mirror_prop'][0], 1):.3f}"
          + (f", cold mirror acceptance {st['mirror_acc'][0] / max(st['mirror_prop'][0], 1):.3f} of {st['mirror_prop'][0]}" if m_prob > 0 else ""),
          flush=True)



def _run_independent(cfg: DictConfig, base_dir: str) -> None:
    n_chains = int(cfg.get("n_chains", 4))
    seed     = int(cfg.seed)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    out_file = _resolve_out(cfg, base_dir)
    tmp_dir  = os.path.join(os.path.dirname(out_file), "_chains")
    os.makedirs(tmp_dir, exist_ok=True)

    chain_paths = [os.path.join(tmp_dir, f"chain_rank{r:02d}.npz")
                   for r in range(n_chains)]

    workers = []
    for rank in range(n_chains):
        w = mp.Process(target=_worker,
                       args=(rank, cfg_dict, 1.0, seed + rank,
                             chain_paths[rank]),
                       daemon=False)
        w.start()
        workers.append(w)

    for w in workers:
        w.join()

    print("Merging chains …", flush=True)
    all_chains, all_nlls = [], []
    par_names = bestfit_nll = None
    final_scales, acc_rates = [], []
    for p in chain_paths:
        d = np.load(p, allow_pickle=True)
        all_chains.append(d["chain"])
        all_nlls.append(d["nll"])
        if par_names is None:
            par_names   = d["par_names"]
            bestfit_nll = float(d["bestfit_nll"])
        final_scales.append(float(d["final_scale"]))
        acc_rates.append(float(d["acceptance_rate"]))

    np.savez(
        out_file,
        chain=np.concatenate(all_chains, axis=0),
        nll=np.concatenate(all_nlls, axis=0),
        par_names=par_names,
        bestfit_nll=bestfit_nll,
        n_chains=n_chains,
        per_chain_acceptance_rates=np.array(acc_rates),
        per_chain_final_scales=np.array(final_scales),
        acceptance_rate=float(np.mean(acc_rates)),
    )
    print(f"Saved merged chain ({n_chains} × {int(cfg.n_steps)} steps) → {out_file}",
          flush=True)



def run_mcmc(cfg: DictConfig, base_dir: str) -> None:
    """Dispatch to the parallel-tempering or independent-chains coordinator."""
    mode = str(cfg.get("mode", "parallel_tempering"))
    print(f"MCMC mode: {mode}  n_chains={cfg.get('n_chains', 4)}", flush=True)

    mp.set_start_method("spawn", force=True)

    if mode == "parallel_tempering":
        _run_pt(cfg, base_dir)
    elif mode == "independent":
        _run_independent(cfg, base_dir)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'parallel_tempering' or 'independent'.")

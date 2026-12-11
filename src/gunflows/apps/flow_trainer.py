"""gunFlowsTrainer: a flow of a GUNDAM likelihood, from the fit to the checked flow, in one run folder.

    gunFlowsTrainer -c configToyOA_100plus10_noDet.yaml -o runs/nl10 -t 8 [--gpu] [--n-fits 4] [key=value ...]
    gunFlowsTrainer -o runs/nl10 --only check            (a later call: the settings are the run's, run.yaml)
    gunFlowsTrainer -o runs/nl10 --from train --to check --dry-run

Port of the scale study's chain (GuNFlows_review): bash/run_fit.sh (fit), studies/scale/pipeline/scale_init.py and
pinned_start.py (start), scale_pipeline.sh, submit_scale.sh and scale_train.sh with the ladder lanes' block chaining (train),
scale_check.py (check), as one command. Steps, in order: fit, start, train, check; sample and mcmc only when asked (--only, --to).
Each reads the run's settings (<run>/run.yaml: DEFAULTS below with the command line's key=value) and what earlier steps wrote, and
writes its own; a step whose output is there is skipped, so a stopped run continues where it stopped.
    <run>/run.yaml
    <run>/inputs/fit/fit.root, fit_<k>.root, *.log        fit: GUNDAM's fit (gundam-interface), fit 0 from the prior values, the others from throws
    <run>/inputs/init/mix.npz, mixbase_c.npz, ensemble_u/  start: starting set and the flow's base; minima.json (the fits kept)
    <run>/flow/training_<tag>/, train_<tag>.log, blocks.json   train: the blocks (blocks.json: their epochs)
    <run>/flow/checks/draws_<tag>.npz, check_<tag>.json   check: draws of the last block's flow with their exact -log L
    <run>/summary.json                                    the flow (tag, epochs) and its check
    <run>/samples/, <run>/mcmc/seed<seed>/                sample, mcmc
Run from the GUNDAM workspace, or give workspace=<folder>; the events as the config expects (e.g. DATASET_FOLDER)."""
import argparse
import csv
import json
import multiprocessing
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from gunflows.reparam import Reparam

DEFAULTS = """
# GUNDAM
config: null              # fit config (-c), e.g. configToyOA_100plus10_noDet.yaml
workspace: null           # folder the fit and the likelihood run from (default: the config's folder)
overrides: []             # override files of the config
data_type: RealData       # data of the fit: RealData (the config's data), Asimov or Toy
threads: 4                # -t: GUNDAM threads of the fit, the starting set and the check
gpu: false                # --gpu: GUNDAM's CUDA backend, the flow trained and sampled on the GPU

# fit: fit 0 starts from the prior values (bash/run_fit.sh); fits 1 .. n_fits-1 from prior throws (seed fit_seed+k)
n_fits: 1
kick: 1.0                 # width of the throws in prior standard deviations
fit_seed: 1000
same_distance: 1.0        # two fits found the same minimum when their distance in the best fit's post-fit covariance is below this ...
same_nll: 0.5             # ... and their -log L differ by less than this (Delta chi2 < 1)

# start (scale_init.py)
phase_space_dim: []       # the parameters the flow models (the ladder: 100 .. 99+NNL); the others are its context
reparam: []               # bounded coordinates [[index, lower, upper], ...] (scale.env's GF_REPARAM)
mirrors: none             # island axes "index:m;index:m" (mirrors.txt)
pinned: true              # parameters fitted onto a limit start from a scan along each (pinned_fix.txt)
start_variance: 1.0       # variance factor of the start along phase_space_dim (scale.env's NL_START_SCALE)
n1: 30000                 # starting draws of the first island

# train: one training in blocks as the ladder's lanes, each continuing the previous one (weights, optimizer moments, the last
# draws, the learning rate where the schedule is)
experiment: paper_fakedata_top1
seed: 42
tag: E7c                  # blocks are flow/training_<tag>_s<seed>_b<k>
epochs: 250000            # the whole training; each block asks for all the epochs still to do and is cut by the job's walltime
lr: 1.1355e-05            # learning rate at epoch 0; a block starting after n epochs starts at lr * lr_decay^n
lr_decay: 0.99999         # per epoch: the scheduler's gamma (configs/scheduler/exponential.yaml)
blocks: null              # or fixed blocks [[epochs, lr], ...]: scale_pipeline.sh's [[45000,1.1355e-05],[45000,7.240e-06],[45000,4.616e-06]]
batch_size: 8000          # training batch and validation set (the ladder: 8000, 5000)
num_val: 5000
gen_batch_size: 5000      # draws each likelihood worker makes per batch
num_samplers: 3           # likelihood workers of the training
sampler_threads: 1
clip_quantile: 0.999      # weights clipped at their batch quantile (the ladder's GF_TRUNC=1 GF_TRUNC_Q=0.999)
temper: 0.2               # adaptive tempering, effective fraction kept (the ladder's GF_TEMPER=0.2); null: off
train_overrides:          # further Hydra overrides of gunflows.apps.train
  - experiment.model.tail_bound=11.0
  - experiment.model.nbins=16

# check, sample (scale_check.py): draws of the last block's flow with their exact -log L
check_draws: 10000
check_seed: 41
sample_draws: 100000
sample_seed: 0

# mcmc: gunflows.apps.mcmc on the best fit's likelihood
mcmc_overrides: []        # e.g. [n_chains=4, n_steps=200000]
"""
STEPS = ["fit", "start", "train", "check", "sample", "mcmc"]
STRINGS = {"config", "workspace", "mirrors", "experiment", "tag"}   # kept as typed (YAML would read 114:0 as a number)
FRACS = (0.0025, 0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)


# ---------------------------------------------------------------------------------------------------- the run folder
def settings(run):
    """The run's settings: DEFAULTS with <run>/run.yaml on top."""
    s = OmegaConf.load(Path(run) / "run.yaml")
    if "fitter_args" in s:   # gundamFitter's arguments, before the fit went through gundam-interface
        raise SystemExit(f"{Path(run) / 'run.yaml'}: fitter_args (gundamFitter arguments) is no longer read; give the config's "
                         f"override files as overrides: [...] and remove fitter_args")
    return OmegaConf.merge(OmegaConf.create(DEFAULTS), s)


def workspace(s):
    return str(Path(s.workspace or Path(s.config).parent).resolve())


def best_fit(run):
    """The fit the start step took as the first island (minima.json), else inputs/fit/fit.root."""
    m = Path(run) / "inputs/init/minima.json"
    return Path(run) / "inputs/fit" / (json.loads(m.read_text())["best_fit"] if m.exists() else "fit.root")


def likelihood(run, s, fit=None):
    """The exact likelihood of the run: GUNDAM's, from a fit file of the run (default its best fit)."""
    from gunflows.backends.gundam import LikelihoodSampler
    return LikelihoodSampler(config_file=str(fit or best_fit(run)), threads=int(s.threads), llh_cwd=workspace(s), gpu=bool(s.gpu))


def finished_blocks(run):
    """The training's blocks with a checkpoint, in order (flow/blocks.json: tag -> epochs)."""
    f = Path(run) / "flow/blocks.json"
    return list(json.loads(f.read_text())) if f.exists() else []


def parse_mirrors(text):
    """"index:m;index:m" (or "none") -> [(index, m), ...]"""
    text = str(text or "none").strip()
    return [] if text == "none" else [(int(a), float(b)) for a, b in (t.split(":") for t in text.split(";"))]


# ---------------------------------------------------------------------------------------------------- fit (bash/run_fit.sh)
def one_fit(s, ws, k, path, log):
    """One GUNDAM fit through gundam-interface, in its own process (its output to log): engine.fit() runs Migrad, then Hesse, and
    writes them to path in gundamFitter's file layout. Fit k > 0 starts from a throw of the free parameters around their priors
    (the config's throw, seed fit_seed + k), scaled to kick prior standard deviations."""
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644); os.dup2(fd, 1); os.dup2(fd, 2)
    from gundam_interface import GundamInterface, GundamLoader, GundamRuntime
    rt = GundamRuntime(loader=GundamLoader(), workDir=ws, configPath=s["config"], overrideList=list(s["overrides"]),
                       dataType=s["data_type"], nCpuThreads=int(s["threads"]), backend="CUDA" if s["gpu"] else None,
                       randomSeed=int(s["fit_seed"]) + k)
    g = GundamInterface(rt); g.configure()
    output = rt.getGundamModule().GundamOutputManager(str(path))
    g.engine.setOutput(output, "FitterEngine")
    g.initialize()
    if k:
        pm = g.getModel().getParametersManager(); pars = pm.getActiveParameterList(); x0 = pm.getParameterValues()
        pm.throwParameters()
        x = x0 + float(s["kick"]) * (pm.getParameterValues() - x0)
        free = np.array([not p.handle.isFixed() for p in pars]); pm.setParameterValues(np.where(free, x, x0))
        g.getMinimizer().updateFitParameterSettings()   # the fit starts from the values set, not from the config's
    with rt.runFromWorkingDirectory():
        g.engine.fit()
    output.close()
    import ROOT   # the config, where gundamFitter writes it: the likelihood sampler rebuilds GUNDAM from the fit file's own config
    f = ROOT.TFile(str(path), "UPDATE")
    f.mkdir("gundam/config", "", True).WriteObject(ROOT.TNamed("unfoldedJson_TNamed", rt._buildConfigBuilder(rt.getGundamModule()).toString()),
                                                   "unfoldedJson_TNamed")
    f.Close()


def run_fit(R, s, dry=False):
    """GUNDAM's fit of the run's config (one_fit), n_fits times: fit 0 from the prior values -> inputs/fit/fit.root; fit k > 0 from
    a throw of the parameters around their priors -> fit_<k>.root. Each writes to a .running.root file, renamed when the fit ends well."""
    out = Path(R) / "inputs/fit"; out.mkdir(parents=True, exist_ok=True); ws = workspace(s)
    for k in range(int(s.n_fits)):
        name = "fit" if k == 0 else f"fit_{k}"; f = out / f"{name}.root"
        if f.exists():
            print(f"fit {k}: {f} is there", flush=True); continue
        print(f"fit {k}: {s.config} in {ws}" + (f", start thrown (kick {s.kick}, seed {int(s.fit_seed) + k})" if k else "")
              + f" -> {f} (log {out / name}.log)", flush=True)
        if dry:
            continue
        p = multiprocessing.get_context("spawn").Process(
            target=one_fit, args=(OmegaConf.to_container(s), ws, k, str(out / f"{name}.running.root"), str(out / f"{name}.log")))
        p.start(); p.join()
        if p.exitcode:
            raise SystemExit(f"fit {k} failed (exit {p.exitcode}): {out / name}.log")
        (out / f"{name}.running.root").rename(f)


# ---------------------------------------------------------------------------------------------------- start (scale_init.py, pinned_start.py)
def limits(llh, names):
    """(D, 2) parameter limits of the backend, -inf/inf where there is none (no limit comes back as None or NaN)."""
    if not hasattr(llh, "get_parameter_limits"):
        return np.tile([-np.inf, np.inf], (len(names), 1))
    lim = np.array([[np.nan if v is None else v for v in llh.get_parameter_limits(str(n))] for n in names], float)
    return np.where(np.isnan(lim), [-np.inf, np.inf], lim)


def pinned_start(f, best, C, lim, names):
    """Starting values of the parameters fitted onto a limit (their error collapses: below 1e-4, or below 0.01 with the best fit
    within 0.001 of the limit; or it means nothing: more than ten times the distance to the limit). Each is scanned alone from its
    limit into its range, the others at the best fit, and starts at the mean and standard deviation of exp(-(-log L rise)) along the
    scan, uncorrelated. f: -log L of a parameter vector; best, C: post-fit values and covariance (changed in place)."""
    sd = np.sqrt(np.clip(np.diag(C), 0, None)); n0 = f(best)
    near = np.minimum(np.abs(best - lim[:, 0]), np.abs(best - lim[:, 1]))
    for i in np.where((sd < 1e-4) | ((sd < 1e-2) & (near <= 1e-3)) | (near < 0.1 * sd))[0]:
        lo, hi = lim[i]
        side = 1 if abs(best[i] - lo) <= abs(best[i] - hi) else -1; edge = lo if side == 1 else hi
        span = (hi - lo) if hi - lo < 100 else 3.0   # an upper limit of 999 means none
        d, r = [0.0], [f(np.r_[best[:i], edge, best[i + 1:]]) - n0]
        for q in FRACS:
            x = best.copy(); x[i] = edge + side * q * span; d.append(q * span); r.append(f(x) - n0)
            if r[-1] - min(r) > 30: break
        g = np.linspace(0, d[-1], 2001); w = np.exp(-(np.interp(g, d, r) - min(r))); w /= w.sum()
        m = (g * w).sum(); s = np.sqrt(((g - m) ** 2 * w).sum())
        old = best[i]; best[i] = edge + side * m; C[i, :] = 0; C[:, i] = 0; C[i, i] = s ** 2
        print(f"pinned at a limit: {names[i]} best {old:.3g} in [{lo}, {hi}]; -log L rise at {', '.join(f'{a:.3g}' for a in d[1:])} inside: "
              f"{', '.join(f'{b:.2f}' for b in r[1:])} -> start {best[i]:.4g} +- {s:.3g}", flush=True)
    return best, C


def log_gauss(Y, m, Cm):
    L = np.linalg.cholesky(Cm); z = np.linalg.solve(L, (Y - m).T)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * len(m) * np.log(2 * np.pi)


def mirrored(x, AX):
    """x and its mirror images x_i -> 2 m - x_i along every combination of the island axes (bit b of k: axis b)."""
    out = []
    for k in range(2 ** len(AX)):
        m = x.copy()
        for b, (i, mp) in enumerate(AX):
            if k >> b & 1: m[i] = 2 * mp - m[i]
        out.append(m)
    return out


def distinct_minima(f, best0, C0, fits, AX, same_distance=1.0, same_nll=0.5):
    """The further minima among fits = [(label, best, covariance, converged)]: a fit is the same minimum as an island already kept
    (the best fit, each kept minimum, and their mirrors) when its distance to that centre in the metric of C0 (the best fit's
    covariance after the pinned-parameter scans), sqrt(d^T C0^+ d), is below same_distance AND its -log L differs by less than
    same_nll (Delta chi2 = 2 Delta(-log L)). Fits that did not converge are dropped. Returns the kept (best, covariance) pairs and
    one row per fit for the log."""
    P = np.linalg.pinv(C0, hermitian=True)   # pseudo-inverse: parameters held fixed in the fit have zero rows
    n0 = f(best0); centres = [(m, n0, "best fit") for m in mirrored(best0, AX)]; kept, rows = [], []
    for label, b, C, conv in fits:
        b = np.asarray(b, float)
        if not conv:
            rows.append({"fit": label, "converged": False, "kept": False, "why": "did not converge"}); continue
        nk = f(b); dist = [float(np.sqrt(max((b - m) @ P @ (b - m), 0.0))) for m, _, _ in centres]
        j = int(np.argmin(dist)); same = dist[j] < same_distance and abs(nk - centres[j][1]) < same_nll
        rows.append({"fit": label, "converged": True, "nll": float(nk), "delta_nll": float(nk - n0), "nearest": centres[j][2],
                     "distance": dist[j], "kept": not same, "why": f"same minimum as {centres[j][2]}" if same else "new minimum"})
        if not same:
            kept.append((b, np.asarray(C, float))); centres += [(m, nk, label) for m in mirrored(b, AX)]
        print(f"fit {label}: -log L {nk:.3f} ({nk - n0:+.3f} from the best fit), distance {dist[j]:.2f} to {centres[j][2]}: {rows[-1]['why']}", flush=True)
    return kept, rows


def make_start(llh, out, n1=30000, mirrors=(), pinned=True, phase_space_dim=(), start_variance=1.0, reparam=None, fits=(), seed=7,
               same_distance=1.0, same_nll=0.5):
    """Starting set of a run, scale_init.py's construction (E6/E7c): island 1 = the best fit and its post-fit covariance; the others
    are its mirrors x -> 2m - x along each island axis and every combination of them, covariances with those rows and columns flipped
    (used only to place the starting guess; the flow and the exact weights do not assume the symmetry); then each further distinct
    minimum of the run's fits (distinct_minima), with its own covariance and its mirrors. Island weights from the exact likelihood at
    the centres, times sqrt(det C) of each further minimum relative to the best fit's (mirrors have the same widths). pinned: the
    pinned_start scans; start_variance (scale.env's NL_START_SCALE) scales the variance of the flow's dimensions. The start is
    Gaussian in the parameters (scale_init.py's default; its START_IN_U variants are not used by any published run).
    llh: a likelihood backend (best fit, post-fit covariance, names, limits, -log L as its first output); fits: the run's further
    fits as (label, best, covariance, converged). Writes <out>/ensemble_u/batch*.npz (exact -log L of draws from the mixture, in
    the flow's coordinates), <out>/mix.npz (its moments: the workers' starting Gaussian and the flow's standardisation) and
    <out>/mixbase_c.npz (the flow's base). Returns the island weights and the table of the fits."""
    RP = reparam if isinstance(reparam, Reparam) else Reparam(reparam or [])
    os.makedirs(f"{out}/ensemble_u", exist_ok=True)
    AX = parse_mirrors(mirrors) if isinstance(mirrors, str) else list(mirrors)
    f = lambda x: llh.inject_params_and_compute_likelihood(np.asarray(x).tolist(), extend_continue=False)[0]
    names = np.array([str(n) for n in llh.get_parameter_names()])
    lim = limits(llh, names); D = len(names)
    best0, C0 = np.asarray(llh.postfit_parameter_values, float), np.asarray(llh.postfit_covariance_matrix, float)
    starts, rows = [(best0, C0)], []
    if len(fits):
        P0 = pinned_start(f, best0.copy(), C0.copy(), lim, names)[1] if pinned else C0
        more, rows = distinct_minima(f, best0, P0, fits, AX, same_distance, same_nll); starts += more
    c = float(start_variance); s = np.ones(D); s[list(phase_space_dim)] = np.sqrt(c)
    cents, covs0, ld = [], [], []
    for g, (best, C) in enumerate(starts):
        best, C = best.copy(), C.copy()
        if pinned:   # parameters fitted onto a limit come out with a collapsed error: started from a scan along each
            best, C = pinned_start(f, best, C, lim, names)
        if c != 1:
            C = C * np.outer(s, s)
            print(f"covariance of the {len(phase_space_dim)} flow dimensions scaled by {c}", flush=True)
        ldg = 0.0 if g == 0 else 0.5 * (np.linalg.slogdet(C)[1] - np.linalg.slogdet(covs0[0])[1])   # volume relative to the best fit's
        for k in range(2 ** len(AX)):   # island k: mirrored along the axes whose bit is set
            m, S = best.copy(), np.ones(D)
            for b, (i, mp) in enumerate(AX):
                if k >> b & 1: m[i] = 2 * mp - m[i]; S[i] = -1
            cents.append(m); covs0.append(C * np.outer(S, S)); ld.append(ldg)
    nll_c = np.array([f(m) for m in cents]); pi = np.exp(-(nll_c - np.array(ld) - (nll_c - np.array(ld)).min())); pi /= pi.sum()
    print(f"{D} parameters; island axes {[(names[i], mp) for i, mp in AX]}; {len(starts)} minima; NLL at the centres {nll_c.round(3)}; "
          f"island weights {pi.round(4)}", flush=True)
    rng = np.random.default_rng(seed); Ns = [n1] + [int(round(n1 * p / pi[0])) for p in pi[1:]]   # noqa: RUF046 (numpy 1 rounds to a float)

    def draw_inside(m, Cc, n):   # n draws of the Gaussian inside the parameter limits (outside them GUNDAM returns 0: not worth evaluating)
        res = []
        while sum(len(y) for y in res) < n:
            Y = rng.multivariate_normal(m, Cc, 20000); res.append(Y[((Y >= lim[:, 0]) & (Y <= lim[:, 1])).all(1)])
        return np.concatenate(res)[:n]

    X = np.concatenate([draw_inside(cents[k], covs0[k], n) for k, n in enumerate(Ns) if n > 0])
    t = time.time(); nll = np.array([f(x) for x in X]); ok = nll > 0
    print(f"{len(X)} exact evaluations in {time.time() - t:.0f} s; {(~ok).sum()} outside the bounds dropped", flush=True)
    X, nll = X[ok], nll[ok]
    a = np.array(Ns, float) / sum(Ns)
    lq = np.logaddexp.reduce([np.log(ak) + log_gauss(X, m, Cc) for ak, m, Cc in zip(a, cents, covs0) if ak > 0], axis=0)
    mm = sum(ak * m for ak, m in zip(a, cents))
    Cm = sum(ak * (Cc + np.outer(m - mm, m - mm)) for ak, m, Cc in zip(a, cents, covs0))
    np.savez(f"{out}/mix.npz", mean=mm, cov=Cm, names=names)
    u = RP.to_u(X); lj = RP.log_jac(u); mean_u, cov_u = RP.moments_to_u(mm, Cm)
    perm = rng.permutation(len(X)); u, nll, lq, lj = u[perm], nll[perm], lq[perm], lj[perm]
    for b in range(int(np.ceil(len(X) / 10000))):
        sl = slice(b * 10000, (b + 1) * 10000)
        np.savez(f"{out}/ensemble_u/batch{b}.npz", data=u[sl], log_p=nll[sl] - lj[sl], log_q=-lq[sl] - lj[sl], mean=mean_u, cov=cov_u,
                 par_names=names, bestfit_nll=float(nll.min()))
    # E7c base: standardisation of the set, components at the island centres, standard normal except in the plane of their separations
    sd = np.sqrt(np.clip(np.diag(cov_u), 1e-12, None)); Dinv = np.diag(1 / sd)
    L = np.linalg.cholesky(Dinv @ cov_u @ Dinv + 1e-6 * np.eye(D)); A = np.linalg.inv(L) @ Dinv
    mus, s2 = [], []
    for m, Cc in zip(cents, covs0):
        mu_u, c_u = RP.moments_to_u(m, Cc); mus.append(A @ (mu_u - mean_u)); s2.append(A @ c_u @ A.T)
    n_isl = 2 ** len(AX)
    seps = [mus[1 << b] - mus[0] for b in range(len(AX))] + [mus[g * n_isl] - mus[0] for g in range(1, len(starts))]
    if seps:
        Q = np.linalg.qr(np.array(seps).T)[0]   # plane of the island separations
        covs = [np.eye(D) - Q @ Q.T + Q @ (Q.T @ cc @ Q) @ Q.T for cc in s2]
    else:   # one island: the base is the standard normal
        covs = [np.eye(D)]
    np.savez(f"{out}/mixbase_c.npz", mu=np.array(mus), cov=np.array(covs), pi=pi)
    if seps:
        v = Q[:, 0]
        print(f"set: {len(X)} points; {len(mus)} islands; base separation {np.linalg.norm(mus[1] - mus[0]):.2f}, "
              f"widths along it {[round(float(np.sqrt(v @ cc @ v)), 3) for cc in s2]}; written {out}", flush=True)
    else:
        print(f"set: {len(X)} points, one island; written {out}", flush=True)
    return pi, rows


def fit_stats(path):
    """(converged, -log L) of a fit file (bestFitStats stores chi2 = -2 log L)."""
    import ROOT
    f = ROOT.TFile(str(path)); t = f.Get("FitterEngine/postFit/bestFitStats"); t.GetEntry(0)
    out = bool(t.GetLeaf("fitConverged").GetValue()), t.GetLeaf("totalLikelihoodAtBestFit").GetValue() / 2
    f.Close()
    return out


def run_start(R, s, dry=False):
    """The run's fits (inputs/fit) -> inputs/init. The first island is fit 0 when it converged, unless another converged fit is
    lower by more than same_nll: then the lowest converged fit (a deeper minimum). So N fits that all find one minimum give the
    1-fit start set bit for bit. The others are read with its likelihood and kept when distinct (distinct_minima)."""
    R = Path(R); init = R / "inputs/init"
    if (init / "mixbase_c.npz").exists():
        print(f"start: {init} is there", flush=True); return
    files = sorted((R / "inputs/fit").glob("fit*.root"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    files = [p for p in files if ".running" not in p.name]
    if dry and not files:
        print(f"start: would read the fits of {R / 'inputs/fit'} and write {init}", flush=True); return
    stats = {p.name: fit_stats(p) for p in files}
    ok = [p for p in files if stats[p.name][0]]
    if not ok:
        raise SystemExit(f"start: none of the fits converged: {[p.name for p in files]}")
    lowest = min(ok, key=lambda p: stats[p.name][1])
    base = files[0] if stats[files[0].name][0] and stats[files[0].name][1] - stats[lowest.name][1] <= float(s.same_nll) else lowest
    print(f"start: fits {[(n, 'converged' if c else 'not converged', round(v, 3)) for n, (c, v) in stats.items()]}; first island {base.name}",
          flush=True)
    if dry:
        return
    if init.exists():   # a start that did not finish: kept aside
        init.rename(init.with_name("init.interrupted_" + time.strftime("%Y%m%d_%H%M%S")))
    llh = likelihood(R, s, base)
    fits = []
    for p in files:
        if p != base:
            b, C, conv = llh.read_fit_result(str(p)); fits.append((p.name, b, C, conv))
    pi, rows = make_start(llh, init, n1=int(s.n1), mirrors=s.mirrors, pinned=bool(s.pinned), phase_space_dim=list(s.phase_space_dim),
                          start_variance=float(s.start_variance), reparam=[list(r) for r in s.reparam], fits=fits,
                          same_distance=float(s.same_distance), same_nll=float(s.same_nll))
    (init / "minima.json").write_text(json.dumps({"best_fit": base.name, "fits": rows, "island_weights": [float(p) for p in pi],
        "rule": f"first island: fit 0 if it converged, unless another converged fit is lower in -log L by more than {s.same_nll} "
                f"(then the lowest converged fit); same minimum: distance below {s.same_distance} in the metric of the first "
                f"island's covariance and |Delta(-log L)| below {s.same_nll}; fits that did not converge dropped"}, indent=1))


# ---------------------------------------------------------------------------------------------------- train (submit_scale.sh, scale_train.sh, the lanes)
def train_overrides(R, s, b, prev, epochs, lr):
    """Hydra overrides of block b (1, 2, ...) of gunflows.apps.train; prev: the previous block's training folder or None."""
    R = Path(R); init = R / "inputs/init"; xs = int(s.seed)
    D = len(np.load(init / "mix.npz")["mean"]) if (init / "mix.npz").exists() else "<parameters of mix.npz>"   # (a dry run)
    ov = [f"experiment={s.experiment}",
          f"experiment.dataset.starting_folder={prev / 'generated_samples' if prev else init / 'ensemble_u'}"]
    if prev:
        ov += ["experiment.trainer.warmup_k=1", f"experiment.trainer.init_weights={prev / 'checkpoints/last_model.pth'}"]
    ov += [f"experiment.dataset.llh_config={best_fit(R)}", f"experiment.dataset.llh_cwd={workspace(s)}",
           f"++experiment.dataset.phase_space_dim=[{','.join(str(int(i)) for i in s.phase_space_dim)}]", f"++experiment.model.total_dim={D}",
           f"experiment.trainer.epochs={int(epochs)}", f"experiment.trainer.batch_size={s.batch_size}", f"experiment.trainer.num_val={s.num_val}",
           f"experiment.dataset.num_samplers={s.num_samplers}", f"++experiment.dataset.threads={s.sampler_threads}",
           f"experiment.dataset.gen_batch_size={s.gen_batch_size}", "++experiment.dataset.plot_grid=false", f"experiment.optim.lr={lr:.6e}",
           "++experiment.trainer.keep_last_n_sampler_ckpts=2", "++experiment.trainer.merge_every=20",
           f"experiment.seed={xs}", f"experiment.trainer.seed={xs}", f"experiment.dataset.seed={xs * 100 + b}",
           f"experiment.dataset.reparam={json.dumps([list(r) for r in s.reparam], separators=(',', ':'))}",
           f"experiment.dataset.start_gaussian={init / 'mix.npz'}", f"experiment.model.mixture_base={init / 'mixbase_c.npz'}",
           f"experiment.trainer.device={'cuda' if s.gpu else 'cpu'}"]
    ov += ["experiment.dataset.llh_kwargs={gpu:true}", "experiment.dataset.sampler_device=cuda"] if s.gpu else []
    ov += [f"++experiment.trainer.loss.kwargs.clip_quantile={s.clip_quantile}"] if s.clip_quantile is not None else []
    ov += [f"++experiment.trainer.loss.kwargs.temper={s.temper}"] if s.temper is not None else []
    return ov + [str(o) for o in s.train_overrides]


def last_validation(out):
    """The epoch of a block's last checkpoint (its last validation row in stage_log.csv), None without one."""
    f = Path(out) / "stage_log.csv"
    if not f.exists() or not (Path(out) / "checkpoints/last_model.pth").exists():
        return None
    rows = [r for r in csv.DictReader(f.open()) if r.get("val_loss")]
    return int(rows[-1]["epoch"]) if rows else None


def run_train(R, s, dry=False):
    """One training of `epochs` epochs in blocks, as the ladder's lanes. Each block asks for all the epochs still to do and is cut
    by the batch job's walltime; the next call continues it in a new block from its weights and optimizer moments
    (checkpoints/last_model.pth) and its last draws (generated_samples), the workers drawing from the flow at once (warmup_k=1),
    at the learning rate the exponential schedule has reached, lr * lr_decay^(epochs done). Block 1 starts from the starting set.
    The epochs a block did: all it asked for when it ended by itself, else its last validation epoch (its last checkpoint).
    With blocks=[[epochs, lr], ...] the blocks are fixed instead (scale_pipeline.sh)."""
    R = Path(R); flow = R / "flow"; flow.mkdir(parents=True, exist_ok=True)
    bj = flow / "blocks.json"; blocks = json.loads(bj.read_text()) if bj.exists() else {}
    done, prev, b = 0, None, 0
    while True:
        b += 1; tag = f"{s.tag}_s{s.seed}_b{b}"; out = flow / f"training_{tag}"
        if tag not in blocks and out.exists() and not dry:
            n = last_validation(out)
            if not n:   # stopped before its first checkpoint after epoch 0: kept aside, the block runs again
                out.rename(out.with_name(f"{out.name}.interrupted_{time.strftime('%Y%m%d_%H%M%S')}"))
            else:           # cut by the walltime: counts with the epochs of its last checkpoint
                blocks[tag] = n; bj.write_text(json.dumps(blocks, indent=1)); print(f"train: block {tag} was cut at epoch {n}", flush=True)
        if tag in blocks:
            done += blocks[tag]; prev = out; print(f"train: block {tag}: {blocks[tag]} epochs ({done} in all)", flush=True); continue
        if s.blocks:   # fixed blocks
            if b > len(s.blocks):
                break
            epochs, lr = s.blocks[b - 1]
        else:          # the ladder's: all the epochs still to do, the learning rate where the schedule is
            if done >= int(s.epochs):
                break
            epochs, lr = int(s.epochs) - done, float(s.lr) * float(s.lr_decay) ** done
        cmd = [sys.executable, "-m", "gunflows.apps.train"] + train_overrides(R, s, b, prev, epochs, lr) + [f"hydra.run.dir={out}"]
        print(f"train: block {tag}, {epochs} epochs from epoch {done}, lr {lr:.6e}: {' '.join(cmd)} > {flow}/train_{tag}.log", flush=True)
        if dry:
            break
        with open(flow / f"train_{tag}.log", "w") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        if r.returncode or not (out / "checkpoints/last_model.pth").exists():
            raise SystemExit(f"train: block {tag} failed (exit {r.returncode}): {flow}/train_{tag}.log")
        blocks[tag] = int(epochs); bj.write_text(json.dumps(blocks, indent=1))
        done += int(epochs); prev = out
    print(f"train: {done} epochs in {len(blocks)} blocks", flush=True)


# ---------------------------------------------------------------------------------------------------- check, sample (scale_check.py)
def draws(R, s, n, seed):
    """n draws (seed) of the last block's flow with their exact -log L."""
    from gunflows.inference import load_training
    R = Path(R); done = finished_blocks(R)
    if not done:
        raise SystemExit("no training block with a checkpoint (flow/blocks.json)")
    tag = done[-1]
    if not list((R / f"flow/training_{tag}/checkpoints").glob("sampler_epoch*.pt")):
        raise SystemExit(f"block {tag} has no flow for drawing yet (checkpoints/sampler_epoch*.pt, written from epoch warmup_k on)")
    flow = load_training(R / f"flow/training_{tag}", start_gaussian=str(R / "inputs/init/mix.npz"))
    th, lq = flow.sample(n, seed=seed)
    llh = likelihood(R, s); t = time.time()
    nll = np.array([llh.inject_params_and_compute_likelihood(list(map(float, x)), extend_continue=False)[0] for x in th])
    print(f"{n} draws of {tag} ({Path(flow.checkpoint).name}), exact -log L in {time.time() - t:.0f} s", flush=True)
    return tag, flow, th, lq, nll


def run_check(R, s, dry=False):
    """check_draws draws (seed check_seed) of the last block's flow, their exact -log L and the check (inference.check_report;
    island mass along the first mirror axis) -> flow/checks/draws_<tag>.npz (th, lq, nll), flow/check_<tag>.json and
    summary.json's flow (tag, seed, epochs: the checkpoint's epoch in its block, global_epoch: in the whole training, check)."""
    from gunflows.inference import check_report
    R = Path(R); done = finished_blocks(R); tag = done[-1] if done else None
    if tag and (R / f"flow/check_{tag}.json").exists():
        print(f"check: flow/check_{tag}.json is there", flush=True); return
    print(f"check: {s.check_draws} draws of {tag or 'the last block'}, seed {s.check_seed}", flush=True)
    if dry:
        return
    tag, flow, th, lq, nll = draws(R, s, int(s.check_draws), int(s.check_seed))
    ax = parse_mirrors(s.mirrors); rep = check_report(th, lq, nll, island_index=ax[0][0] if ax else None)
    rep.update(tag=tag, checkpoint=Path(flow.checkpoint).name, log_norm=flow.log_norm)
    (R / "flow/checks").mkdir(parents=True, exist_ok=True)
    np.savez(R / f"flow/checks/draws_{tag}.npz", th=th, lq=lq, nll=nll)
    (R / f"flow/check_{tag}.json").write_text(json.dumps(rep, indent=1))
    sm = R / "summary.json"; summary = json.loads(sm.read_text()) if sm.exists() else {}
    blocks = json.loads((R / "flow/blocks.json").read_text()); e = int(Path(flow.checkpoint).stem.removeprefix("sampler_epoch"))
    summary["flow"] = {"tag": tag, "seed": int(s.seed), "epochs": e, "global_epoch": sum(list(blocks.values())[:list(blocks).index(tag)]) + e,
                       "check": {"draws": rep["draws"], "useful_percent": round(100 * rep["useful"] / rep["draws"], 2),
                                 "raw_percent": round(100 * rep["useful_raw"] / rep["draws"], 2), "k_hat": round(rep["k_hat"], 2),
                                 "wasted_percent": round(100 * rep["wasted"], 2)}}
    sm.write_text(json.dumps(summary, indent=1))
    print(f"check: {tag}: useful {summary['flow']['check']['useful_percent']} %, k-hat {rep['k_hat']:.2f}, island mass "
          f"{100 * rep['island_mass']:.2f} +- {100 * rep['island_mass_error']:.2f} %, wasted {100 * rep['wasted']:.2f} %", flush=True)


def run_sample(R, s, dry=False):
    """sample_draws draws (seed sample_seed) of the last block's flow with their exact -log L and log weight -nll - lq (-inf
    outside the bounds) -> samples/draws_<tag>_<n>_s<seed>.npz."""
    R = Path(R); n, seed = int(s.sample_draws), int(s.sample_seed)
    print(f"sample: {n} draws of the last block, seed {seed}", flush=True)
    if dry:
        return
    tag, _, th, lq, nll = draws(R, s, n, seed)
    (R / "samples").mkdir(exist_ok=True); f = R / f"samples/draws_{tag}_{n}_s{seed}.npz"
    ok = nll > 0
    np.savez(f, th=th, lq=lq, nll=nll, log_w=np.where(ok, -nll - lq, -np.inf), names=np.load(R / "inputs/init/mix.npz")["names"])
    print(f"sample: written {f} ({(~ok).sum()} outside the bounds)", flush=True)


# ---------------------------------------------------------------------------------------------------- mcmc
def run_mcmc(R, s, dry=False):
    """gunflows.apps.mcmc on the run's best fit, with the run's mirror axes -> mcmc/seed<seed>/ (a new call continues the chain)."""
    R = Path(R); ov = [str(o) for o in s.mcmc_overrides]
    seed = next((o.split("=", 1)[1] for o in ov if o.startswith("seed=")), "42"); out = R / f"mcmc/seed{seed}"
    cmd = [sys.executable, "-m", "gunflows.apps.mcmc", f"likelihood.config={best_fit(R)}", f"likelihood.cwd={workspace(s)}",
           f"likelihood.threads_per_chain={s.threads}", f"device={'gpu' if s.gpu else 'cpu'}", f"mirrors='{s.mirrors}'",
           f"save_dir={out}", f"hydra.run.dir={out}/run"] + ov
    print(f"mcmc: {' '.join(cmd)} > {out}.log", flush=True)
    if dry:
        return
    out.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.log", "a") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    if r.returncode:
        raise SystemExit(f"mcmc failed (exit {r.returncode}): {out}.log")


RUNNERS = {"fit": run_fit, "start": run_start, "train": run_train, "check": run_check, "sample": run_sample, "mcmc": run_mcmc}


class FlowTrainer:
    """gunFlowsTrainer from Python: the same steps, settings and run folder as the command.

        runtime = GundamRuntime(loader=GundamLoader(), workDir="workspace", configPath="config.yaml", nCpuThreads=4)
        trainer = FlowTrainer("runs/nl10", runtime, phase_space_dim=[100, 101], epochs=20000)
        trainer.fit(); trainer.start(); trainer.train(); trainer.check()

    runtime (a gundam_interface.GundamRuntime) gives the GUNDAM config, its folder (workspace), its overrides and the threads;
    the keyword arguments are settings (DEFAULTS above). A run folder that has a run.yaml keeps its settings unless given again."""

    def __init__(self, run, runtime=None, **overrides):
        self.run = Path(run).resolve()
        s = settings(self.run) if (self.run / "run.yaml").exists() else OmegaConf.create(DEFAULTS)
        if runtime is not None:
            s = OmegaConf.merge(s, {"config": str(runtime.absoluteConfigPath), "workspace": str(runtime.absoluteWorkDir),
                                    "threads": int(runtime.nCpuThreads),
                                    "overrides": [str(p) for p in runtime.absoluteOverridePaths]})
        s = OmegaConf.merge(s, overrides)
        if s.workspace:
            s.workspace = str(Path(s.workspace).resolve())
        if not s.config:
            raise ValueError("no GUNDAM config: give a runtime (or config=...)")
        self.run.mkdir(parents=True, exist_ok=True); OmegaConf.save(s, self.run / "run.yaml")
        self.settings = s

    def fit(self):
        run_fit(self.run, self.settings)

    def start(self):
        run_start(self.run, self.settings)

    def train(self):
        run_train(self.run, self.settings)

    def check(self):
        """The check (inference.check_report of check_draws draws); returns summary.json's flow."""
        run_check(self.run, self.settings)
        return json.loads((self.run / "summary.json").read_text())["flow"]

    def sample(self):
        run_sample(self.run, self.settings)

    def mcmc(self):
        run_mcmc(self.run, self.settings)


def main(argv=None):
    p = argparse.ArgumentParser(prog="gunFlowsTrainer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config-file", dest="config", help="GUNDAM fit config (relative to the workspace or the current folder)")
    p.add_argument("-o", "--out-dir", dest="run", required=True, help="run folder")
    p.add_argument("-t", "--nb-threads", dest="threads", type=int, help="GUNDAM threads")
    p.add_argument("--gpu", action="store_true", default=None, help="GUNDAM's CUDA backend and the flow on the GPU")
    p.add_argument("--n-fits", dest="n_fits", type=int, help="fits: one from the prior values, the others from prior throws")
    p.add_argument("--only", choices=STEPS, help="run this step only")
    p.add_argument("--from", dest="first", choices=STEPS, help="first step (default fit)")
    p.add_argument("--to", dest="last", choices=STEPS, help="last step (default check)")
    p.add_argument("-d", "--dry-run", action="store_true", help="print what each step would do, run nothing")
    p.add_argument("overrides", nargs="*", help="settings, key=value (DEFAULTS in gunflows/apps/flow_trainer.py)")
    a = p.parse_args(argv)
    R = Path(a.run).resolve()
    s = settings(R) if (R / "run.yaml").exists() else OmegaConf.create(DEFAULTS)
    for o in a.overrides:
        k, v = o.split("=", 1)
        s = OmegaConf.merge(s, {k: v} if k in STRINGS else OmegaConf.from_dotlist([o]))
    cli = {k: getattr(a, k) for k in ("threads", "gpu", "n_fits") if getattr(a, k) is not None}
    if a.config:
        ws = Path(s.workspace) if s.workspace else Path.cwd()
        cli["config"] = str((ws / a.config).resolve() if (ws / a.config).exists() else Path(a.config).resolve())
    s = OmegaConf.merge(s, cli)
    if s.workspace:
        s.workspace = str(Path(s.workspace).resolve())
    if not s.config:
        p.error("no GUNDAM config: give -c (the first call of a run)")
    todo = [a.only] if a.only else STEPS[STEPS.index(a.first or "fit"):STEPS.index(a.last or "check") + 1]
    print(f"gunFlowsTrainer: run {R}, steps {todo}{' (dry run)' if a.dry_run else ''}", flush=True)
    if not a.dry_run:
        R.mkdir(parents=True, exist_ok=True); OmegaConf.save(s, R / "run.yaml")
    else:
        print(OmegaConf.to_yaml(s), flush=True)
    for st in todo:
        print(f"===== {st} at {time.strftime('%Y-%m-%d %H:%M:%S')} =====", flush=True)
        RUNNERS[st](R, s, dry=a.dry_run)
    print(f"gunFlowsTrainer: done at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()

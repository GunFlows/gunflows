"""gunFlowsTrainer on a tiny GUNDAM likelihood, every step: fit, start, train, check; then the flow reloaded.

The workspace is written here: 12 bins of a variable X, a normalization parameter on each bin (prior 1 +- 0.1, no correlation),
Poisson likelihood, data = 1.1 x the prediction. Each bin is then its own problem with a closed-form minimum, so GUNDAM's fit and
GUNDAM's likelihood seen through gunflows (the backend that the start, the training's workers and the check use) are checked
against numbers computed here, not against GUNDAM itself. The flow models 4 of the parameters, the other 8 are its context.
Needs GUNDAM's Python interface and gundamFitter (the CI job `gundam`); skipped without them.
"""
import json
import shutil
import subprocess

import numpy as np
import pytest

GUNDAM = pytest.importorskip("GUNDAM")
uproot = pytest.importorskip("uproot")
pytestmark = pytest.mark.skipif(shutil.which("gundamFitter") is None or shutil.which("gunFlowsTrainer") is None,
                                reason="needs gundamFitter and gunFlowsTrainer on PATH")

NB, SIGMA, SCALE = 12, 0.1, 1.1
YIELD = 40.0 + 10.0 * np.arange(NB)   # prediction of bin k at the prior: two events of weight 20 + 5 k


def write_workspace(ws):
    with uproot.recreate(ws / "events.root") as f:
        t = f.mktree("events", {"X": "float64", "weight": "float64"})
        t.extend({"X": np.repeat(np.arange(NB) + 0.5, 2), "weight": np.repeat(YIELD / 2, 2)})
    model = {"tree": "events", "filePathList": ["events.root"], "nominalWeightFormula": "weight"}   # relative: read from the workspace
    pars = [{"name": f"norm_{k}", "parameterIndex": k, "priorValue": 1.0, "stdDev": SIGMA,
             "dialSetDefinitions": [{"dialType": "Normalization", "applyCondition": f"X >= {k} && X < {k + 1}"}]} for k in range(NB)]
    config = {"fitterEngineConfig": {
        "generateSamplePlots": False, "generateOneSigmaPlots": False, "scanParameters": False,
        "minimizerConfig": {"minimizer": "Minuit2", "algorithm": "Migrad", "errors": "Hesse", "tolerance": 1e-6, "print_level": 0},
        "likelihoodInterfaceConfig": {
            "jointProbabilityConfig": {"type": "PoissonLLH"},
            "datasetList": [{"name": "tiny", "model": model, "selectedDataEntry": "observed",
                             "data": [dict(model, name="observed", nominalWeightFormula=f"{SCALE}*weight")]}],
            "propagatorConfig": {
                "sampleSetConfig": {"sampleList": [{"name": "bins", "binning": {
                    "binningDefinition": [{"name": "X", "edges": list(range(NB + 1))}]}}]},
                "parametersManagerConfig": {"parameterSetList": [{
                    "name": "norms", "isEnabled": True, "nominalStepSize": 0.01, "parameterDefinitions": pars}]}}}}}
    (ws / "tiny.json").write_text(json.dumps(config, indent=1))


def nll_exact(p):
    """-log L at parameters p: per bin y p - d + d ln(d / (y p)) (Poisson, d = 1.1 y) + (p - 1)^2 / (2 sigma^2) (prior)."""
    y, d = YIELD, SCALE * YIELD
    return float(np.sum(y * p - d + d * np.log(d / (y * p)) + 0.5 * (p - 1) ** 2 / SIGMA ** 2))


def expected_minimum():
    """Each bin's zero of derivative, p^2/sigma^2 + (y - 1/sigma^2) p - d = 0, and the -log L there."""
    y, d, a = YIELD, SCALE * YIELD, 1 / SIGMA ** 2
    p = (-(y - a) + np.sqrt((y - a) ** 2 + 4 * a * d)) / (2 * a)
    return p, nll_exact(p)


def flow_trainer(run, *args, cwd):
    r = subprocess.run(["gunFlowsTrainer", "-o", str(run), *args], cwd=cwd, capture_output=True, text=True, check=False)
    print(r.stdout[-4000:], r.stderr[-4000:])
    assert r.returncode == 0, f"gunFlowsTrainer {' '.join(args)} failed"


def test_gundam_tiny(tmp_path):
    from gunflows.apps.flow_trainer import fit_stats, likelihood, settings
    from gunflows.inference import load_run

    ws, run = tmp_path / "workspace", tmp_path / "run"
    ws.mkdir(); write_workspace(ws)
    p, nll_min = expected_minimum()

    # fit: fit 0 from the prior values, fit 1 from a throw; both must find the one minimum
    flow_trainer(run, "-c", "tiny.json", "-t", "2", "--n-fits", "2", "--to", "fit", cwd=ws)
    for f in ("fit.root", "fit_1.root"):
        converged, nll = fit_stats(run / "inputs/fit" / f)
        assert converged and nll == pytest.approx(nll_min, abs=1e-5), (f, nll, nll_min)

    # GUNDAM's likelihood through gunflows: the fit's point and its -log L, and -log L elsewhere
    s = settings(run); llh = likelihood(run, s)
    best = np.asarray(llh.postfit_parameter_values, float)
    np.testing.assert_allclose(best, p, rtol=1e-4)
    for x in (p, p + 0.05 * np.sin(np.arange(NB))):
        nll = llh.inject_params_and_compute_likelihood(list(map(float, x)), extend_continue=False)[0]
        assert nll == pytest.approx(nll_exact(x), abs=1e-8)

    # start, train (a small flow, a few epochs), check
    flow_trainer(run, "--from", "start", "--to", "check", "phase_space_dim=[8,9,10,11]", "n1=4000",
                 "epochs=60", "batch_size=500", "num_val=500", "gen_batch_size=1000", "num_samplers=2", "check_draws=2000",
                 "train_overrides=[experiment.model.tail_bound=11.0,experiment.model.nbins=8,experiment.model.nflows=4,"
                 "experiment.model.hidden=32,experiment.model.n_context_flows=2,experiment.model.hidden_dim=32,"
                 "experiment.trainer.warmup_k=20,experiment.trainer.stage_len=20,experiment.trainer.val_every=10]", cwd=ws)
    minima = json.loads((run / "inputs/init/minima.json").read_text())
    assert minima["best_fit"] == "fit.root" and [r["kept"] for r in minima["fits"]] == [False]
    summary = json.loads((run / "summary.json").read_text())["flow"]
    assert summary["global_epoch"] > 0 and summary["check"]["draws"] == 2000
    print("check:", summary)

    # the flow reloaded from the run folder: its log_prob is the log q it sampled with, the check's draws have GUNDAM's -log L
    flow = load_run(run)
    theta, log_q = flow.sample(500, seed=0)
    assert theta.shape == (500, NB) and np.isfinite(log_q).all()
    np.testing.assert_allclose(flow.log_prob(theta), log_q, atol=1e-3)
    chk = np.load(run / f"flow/checks/draws_{summary['tag']}.npz")
    th, nll = chk["th"][:5], chk["nll"][:5]
    np.testing.assert_allclose(nll, [nll_exact(t) for t in th], atol=1e-6)

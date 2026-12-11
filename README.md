# gunflows

Train and sample conditional normalizing flows for high-dimensional likelihoods.

`gunflows` is `pip install`-able and has **no dependency on GUNDAM or ROOT**. The
likelihood a flow is trained against is resolved at runtime from a dotted path
(`sampler_target`, e.g. `gunflows.backends.gundam.LikelihoodSampler`), so the
core library never imports a concrete backend. GUNDAM/ROOT is one such backend,
used for the physics analyses this repo was built for; `gunflows.backends.toy` is a second,
GUNDAM-free backend that exists purely to demonstrate (and test) that gunflows
works against any likelihood implementing the same small interface.

## Install

Standalone:

```bash
pip install .          # from a checkout of this repo
```

Requires Python >= 3.10. Pulls in `torch`, `hydra-core`, `omegaconf`, `numpy`,
`scipy`, `matplotlib`, `normflows` and `gundam-interface` >= 0.14.0 (pure Python). No GUNDAM, no ROOT,
no container needed for the core library or the toy-likelihood demo.

With GUNDAM: build GUNDAM with its Python interface as in its README (`$REPO_DIR`,
`$BUILD_DIR`, `$INSTALL_DIR`; its branch `experimental/BackendsImplementations`, for the
CPU and CUDA backends), then install gunflows next to it. With `nvcc` on the `PATH`, the
build includes the CUDA backend (set `-D CMAKE_CUDA_ARCHITECTURES=...` for your GPU).

```bash
cd $BUILD_DIR/gundam
cmake -D CMAKE_INSTALL_PREFIX:PATH=$INSTALL_DIR/gundam -D CMAKE_BUILD_TYPE=Release -D WITH_PYTHON_INTERFACE=ON $REPO_DIR/gundam/.
make install -j4
source $INSTALL_DIR/gundam/setup.sh
pip install .          # gunflows, from a checkout of this repo
```

gunflows reaches GUNDAM through `gundam-interface` (`GundamRuntime`, `GundamInterface`);
`gunflows.backends.gundam` is the only place in the codebase that imports GUNDAM/ROOT,
and only when it is used.

Or all of it in Docker, with Jupyter. CPU:

```bash
docker build -t gunflows .
docker run --rm -p 8888:8888 -v "$PWD/examples:/work" -w /work gunflows
```

GPU (GUNDAM's CUDA backend in the likelihood workers, the flow trained on the GPU; CUDA 12.4, NVIDIA driver >= 550):

```bash
docker build --build-arg BASE=rootproject/root:6.32.00-ubuntu22.04 --build-arg GPU=1 -t gunflows:gpu .
docker run --rm --gpus all -p 8888:8888 -v "$PWD/examples:/work" -w /work gunflows:gpu
```

## A flow of a GUNDAM likelihood

From the fit to the checked flow, in one run folder. Steps: `fit` (GUNDAM's fit through gundam-interface) → `start`
(starting draws and mixture base from the fit) → `train` (blocks, each continuing the previous
one, cut by the job's walltime) → `check` (draws of the flow against the exact likelihood).
`sample` and `mcmc` on request.

Two ways to run them, with the same steps, settings and run folder:

**1. Python API: `FlowTrainer`**, on a `gundam_interface` runtime (`examples/gundam_walkthrough.ipynb`):

```python
from gundam_interface import GundamLoader, GundamRuntime
from gunflows.apps.flow_trainer import FlowTrainer
runtime = GundamRuntime(loader=GundamLoader(), workDir="workspace", configPath="config.yaml", nCpuThreads=8)
trainer = FlowTrainer("runs/nl10", runtime, phase_space_dim=list(range(100, 110)), mirrors="114:0")   # gpu=True on a GPU
trainer.fit(); trainer.start(); trainer.train(); trainer.check()
```

**2. Command line: `gunFlowsTrainer`** (installed with gunflows), e.g. in a batch job:

```bash
gunFlowsTrainer -c config.yaml -o runs/nl10 -t 8 phase_space_dim=[100,101,102,103,104,105,106,107,108,109] mirrors=114:0
gunFlowsTrainer -o runs/nl10 --only fit --n-fits 4     # fit 0 from the prior, 3 from thrown starts: one island per distinct minimum
gunFlowsTrainer -o runs/nl10 --from train --to check   # the training continues where it stopped
gunFlowsTrainer -o runs/nl10 --only sample             # draws of the trained flow
gunFlowsTrainer -o runs/nl10 --to check --dry-run      # what each step would do
```

Settings are keyword arguments (API) or `key=value` (command line); defaults and their
meaning: `DEFAULTS` in `gunflows/apps/flow_trainer.py`. They are saved in `<run>/run.yaml`
and reused by later calls. Run folder: `inputs/fit` (fits), `inputs/init` (starting set,
`minima.json`), `flow/training_<tag>_s<seed>_b<k>` (blocks), `flow/checks`, `summary.json`.

On a GPU: `gpu=True` (API) or `--gpu` (command line) runs the fits and the likelihood workers
on GUNDAM's CUDA backend and trains and samples the flow on the GPU. The likelihood alone
chooses its backend through gundam-interface: `LikelihoodSampler(..., backend="CUDA")`
(`"CPU"`, `"MPS"`; the default keeps the GUNDAM config's choice).

Use a trained flow:

```python
from gunflows.inference import load_run, check_report
flow = load_run("runs/nl10")                 # the run's checked flow (or load_training("<training folder>"))
theta, log_q = flow.sample(10_000, seed=0)   # parameter values, log density of the flow at them
log_q = flow.log_prob(theta)
report = check_report(theta, log_q, nll)     # nll: exact -log L at theta -> useful draws, k-hat, ...
```

## Quickstart

See `examples/toy_llh_walkthrough.ipynb` for a runnable, step-by-step notebook
(dataset → model → train → sample) using the GUNDAM-free `ToyLLH` backend.

Minimal shape of the API:

```python
from gunflows.dataset import StreamingDataset
from gunflows.utils.build_flow import build_base, build_flow_layers, build_model
from gunflows.losses.importance_losses import kl_symmetric

dataset = StreamingDataset(
    phase_space_dim=list(range(50, 60)),
    with_sampler=True,
    sampler_target="gunflows.backends.toy.ToyLLH",
    llh_config="toy",
)
base = build_base(dataset.ndim)
flows = build_flow_layers(nflows=8, dim_spline=10, hidden=128, nlayers=1, nbins=12,
                           tail_bounds=..., n_context=dataset.ndim - 10)
model = build_model(base, flows, dataset, device="cpu")
```

Or use the Hydra CLI entry points:

```bash
python -m gunflows.apps.train experiment=toy_llh        # train
python -m gunflows.apps.sample experiment=toy_llh ...    # sample from a checkpoint
python -m gunflows.apps.mcmc likelihood.sampler_target=gunflows.backends.toy.ToyLLH ...
```

The CLI entry points (`gunflows.apps`), their Hydra configs (`gunflows.configs`) and the
two likelihood backends (`gunflows.backends`) are part of the pip package. To plug in your
own likelihood, write a class matching
`gunflows.likelihood_sampler.base.LikelihoodSamplerProtocol` and point
`sampler_target` at it.

## Repo layout

```
src/gunflows/           the pip-installable library
  dataset/              StreamingDataset (background sampler workers + on-disk batches)
  flows/                SystematicFlow: CovFlow (fixed Gaussian base) + ContextFlow + spline flows
  losses/                importance-weighted forward/reverse/symmetric KL losses
  trainer/               StreamingTrainer: epoch loop, dataset refresh/re-split, NF-bootstrap staging
  likelihood_sampler/    NFSamplerProcess (background worker), MCMC engine, backend protocol
  utils/                 flow-building helpers
  inference.py           a trained flow: load, sample, log_prob, check
  mixture_base.py        Gaussian-mixture base of the flow (one component per posterior mode)
  reparam.py             bounded parameters mapped to an unbounded flow coordinate (logit, log)
  apps/                  CLI entry points: train.py, sample.py, mcmc.py, flow_trainer.py (gunFlowsTrainer)
  configs/               their Hydra config groups (dataset/model/trainer/experiment/...)
  backends/gundam/       GUNDAM/ROOT-backed LikelihoodSampler (the only GUNDAM import site)
  backends/toy/          GUNDAM-free demo likelihood (60 iid dims: 50 Gaussian + 10 skew-normal)

examples/                toy_llh_walkthrough.ipynb — quickstart notebook (toy likelihood)
                         gundam_walkthrough.ipynb — GUNDAM through gundam-interface, FlowTrainer, diagnostics
tests/                   pytest suite
Dockerfile               CPU or GPU image: GUNDAM, gunflows, Jupyter
.github/workflows/       CI: builds GUNDAM's backends branch, runs the tests
```

## Pluggable likelihood interface

Any object with this shape can be used as `sampler_target`, without `src/gunflows`
importing it by name (see `gunflows.likelihood_sampler.base`):

- `get_parameter_names() -> list[str]`
- `inject_params_and_compute_likelihood(params, extend_continue=False) -> (nll, _, _)`
- `postfit_parameter_values`, `postfit_covariance_matrix` — used as the reference
  point/covariance for the initial Gaussian proposal and for standardization

`gunflows/backends/toy/likelihood.py` is the minimal reference implementation of this
interface; `gunflows/backends/gundam/likelihoodSampler.py` is the GUNDAM/ROOT one.

## Tests

```bash
pytest tests/
```

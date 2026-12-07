#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================================
#  Title: train.py
#  Author: Mathias El Baz
#  Date: 28/01/2025
#  Description:
#       Hydra entry point: build dataset/model/optim/scheduler, instantiate
#       experiment trainer and run training.
# =============================================================================
from __future__ import annotations

import json
import os

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig

from gunflows.utils.build_flow import build_base, build_flow_layers, build_model


if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", eval)

if not OmegaConf.has_resolver("len"):
    OmegaConf.register_new_resolver("len", lambda x: len(x))


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    if "experiment" in cfg:
        cfg = cfg.experiment

    torch.manual_seed(cfg.seed if "seed" in cfg else 42)

    # the bounded-coordinate list and the mixture base, also as the files the scale study wrote next to each training
    run_dir = HydraConfig.get().runtime.output_dir
    with open(os.path.join(run_dir, "reparam.json"), "w") as f:
        json.dump([list(r) for r in (cfg.dataset.get("reparam") or [])], f)
    if cfg.model.get("mixture_base"):
        with open(os.path.join(run_dir, "mixbase.json"), "w") as f:
            json.dump(os.path.abspath(str(cfg.model.mixture_base)), f)

    dataset = instantiate(cfg.dataset)
    mode = "files" if (hasattr(cfg, "data") and cfg.data.get("starting_folder", None)) else "sampler"
    print(f"Dataset mode: {mode}.")
    print(f"Dataset loaded with {len(dataset)} samples.")

    base = build_base(cfg.model.total_dim, cfg.model.get("mixture_base"))
    tail_bounds = torch.ones(cfg.model.dim_spline) * cfg.model.tail_bound
    flows = build_flow_layers(
        cfg.model.nflows,
        cfg.model.dim_spline,
        cfg.model.hidden,
        cfg.model.nlayers,
        cfg.model.nbins,
        tail_bounds,
        n_context=cfg.model.total_dim - cfg.model.dim_spline,
    )
    model = build_model(
        base,
        flows,
        dataset,
        cfg.model.context_transform,
        cfg.model.freeze_covflow,
        cfg.model.n_context_flows,
        cfg.model.n_hidden_layers,
        cfg.model.hidden_dim,
        device=cfg.trainer.device,
    ).to(cfg.trainer.device)
    print(f"Model built with {len(flows)} flow layers.")
    init = cfg.trainer.get("init_weights")   # continuation of an earlier training block: its weights ...
    if init:
        model.load_state_dict(torch.load(str(init), map_location=cfg.trainer.device)); print("weights from", init)

    optimizer = instantiate(cfg.optim, params=model.parameters())
    opt0 = os.path.join(os.path.dirname(str(init or "")), "last_optim.pth")   # ... and, from a last_model.pth, the optimizer's moments
    if init and str(init).endswith("last_model.pth") and os.path.isfile(opt0):
        optimizer.load_state_dict(torch.load(opt0, map_location=cfg.trainer.device, weights_only=False)); print("optimizer state from", opt0)
        for g in optimizer.param_groups: g["lr"] = cfg.optim.lr   # the block's own learning rate, not the previous block's saved one
    scheduler = instantiate(cfg.scheduler, optimizer=optimizer) if "scheduler" in cfg else None

    trainer = instantiate(
        cfg.trainer,
        cfg=cfg,
        model=model,
        dataset=dataset,
        optimizer=optimizer,
        scheduler=scheduler,
        _recursive_=False,
    )
    print("Trainer instantiated.")
    trainer.train()


if __name__ == "__main__":
    main()

"""A frozen small flow keeps its log_prob: guards the flow definition (layers, reparametrisation of bounded coordinates,
standardisation, mixture base, checkpoint loading). Any change in how a flow is built or evaluated shows here.

The fixture (tests/data/frozen_flow) is a toy-backend training with the scale-study settings: one bounded coordinate
(reparam), starting Gaussian, mixture base, clipped and tempered loss; small model (nflows 4, hidden 32, nbins 8, 2 context
flows of 32). reference.npz holds parameter sets (draws of that flow, seed 0) and the log_prob the flow gave at them.
Made on Baobab CPU (GUNDAM CI image, torch CPU), where this test gives them bit for bit; other CPUs may differ in the last
float32 digits, hence the tolerance.
"""
from pathlib import Path

import numpy as np

from gunflows.inference import load_training

DATA = Path(__file__).parent / "data" / "frozen_flow"


def test_frozen_flow_log_prob():
    ref = np.load(DATA / "reference.npz")
    flow = load_training(DATA, start_gaussian=str(DATA / "start.npz"))
    np.testing.assert_allclose(flow.log_prob(ref["theta"]), ref["log_prob"], rtol=1e-6, atol=1e-5)

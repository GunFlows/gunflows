"""Bounded parameters mapped to an unbounded flow coordinate, with the Jacobian of the map.

The flow is trained in u-space, u = T(theta), elementwise:
  two-sided [lb, ub] : u = logit((theta - lb) / (ub - lb))
  one-sided theta>=lb: u = log(theta - lb)
  others             : u = theta
so that theta = T^-1(u) is always inside the bounds. Densities transform with the Jacobian:
  log p_u(u) = log p_theta(theta) + log|dtheta/du|,    stored NLL_u = NLL_theta - log|dtheta/du|
  log q_u(u) = log q_theta(theta) + log|dtheta/du|
The specification is a list of [index, lb, ub] (ub = None for a one-sided bound): the dataset's `reparam` entry, saved with
each training as reparam.json. An empty list is the identity.
"""
import json

import numpy as np


class Reparam:
    def __init__(self, spec=()):
        self.spec = [tuple(s) for s in (spec or [])]

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls(json.load(f))

    def enabled(self):
        return len(self.spec) > 0

    def to_u(self, theta):
        u = np.array(theta, dtype=np.float64, copy=True)
        for i, lb, ub in self.spec:
            t = u[..., i]
            if ub is None:
                u[..., i] = np.log(np.clip(t - lb, 1e-300, None))
            else:
                r = np.clip((t - lb) / (ub - lb), 1e-12, 1 - 1e-12)
                u[..., i] = np.log(r) - np.log1p(-r)
        return u

    def to_theta(self, u):
        th = np.array(u, dtype=np.float64, copy=True)
        for i, lb, ub in self.spec:
            v = th[..., i]
            th[..., i] = lb + np.exp(v) if ub is None else lb + (ub - lb) / (1 + np.exp(-v))
        return th

    def log_jac(self, u):
        """log|dtheta/du| summed over the reparametrised coordinates."""
        u = np.asarray(u, dtype=np.float64)
        out = np.zeros(u.shape[:-1])
        for i, lb, ub in self.spec:
            v = u[..., i]
            out += v if ub is None else np.log(ub - lb) - np.logaddexp(0, v) - np.logaddexp(0, -v)
        return out

    def moments_to_u(self, mean, cov):
        """Delta-method mean and covariance in u-space (used as the standardisation of the flow)."""
        mean_u = self.to_u(mean)
        J = np.ones(len(mean))
        for i, lb, ub in self.spec:
            t = mean[i]
            J[i] = 1 / (t - lb) if ub is None else (ub - lb) / ((t - lb) * (ub - t))
        return mean_u, cov * np.outer(J, J)

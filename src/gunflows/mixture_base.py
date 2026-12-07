"""Gaussian-mixture base distribution for the flow: one full-covariance component per posterior mode, in the base space of
the flow (before the CovFlow), with trainable mixture weights. Exact log-density.
Built from an npz with mu (K, D), cov (K, D, D), pi (K,) (the model's `mixture_base` entry, saved with each training as
mixbase.json), or empty with only its shape, for loading a checkpoint: every array of it is in the state dict."""
import numpy as np
import torch
import torch.nn as nn


class MixtureBase(nn.Module):
    def __init__(self, path=None, n_modes=None, dim=None):
        super().__init__()
        if path is not None:
            d = np.load(path)
            mu, cov, pi = d["mu"], d["cov"], d["pi"]
        else:   # shape only; load_state_dict fills mu, L, logits, half_logdet
            mu, cov, pi = np.zeros((n_modes, dim)), np.broadcast_to(np.eye(dim), (n_modes, dim, dim)), np.full(n_modes, 1.0 / n_modes)
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("L", torch.linalg.cholesky(torch.as_tensor(cov, dtype=torch.float32)))
        self.logits = nn.Parameter(torch.log(torch.as_tensor(pi, dtype=torch.float32)))
        K, D = self.mu.shape
        self.n_modes, self.d = K, D
        self.register_buffer("half_logdet", torch.log(torch.diagonal(self.L, dim1=-2, dim2=-1)).sum(-1))

    def log_prob(self, z):
        diff = (z[:, None, :] - self.mu[None]).transpose(0, 1)                        # (K, N, D)
        y = torch.linalg.solve_triangular(self.L, diff.transpose(1, 2), upper=False)  # (K, D, N)
        comp = -0.5 * (y * y).sum(1) - self.half_logdet[:, None] - 0.5 * self.d * np.log(2 * np.pi)  # (K, N)
        return torch.logsumexp(torch.log_softmax(self.logits, 0)[:, None] + comp, 0)

    def forward(self, num_samples=1):
        k = torch.distributions.Categorical(logits=self.logits.detach()).sample((num_samples,))
        eps = torch.randn(num_samples, self.d, device=self.mu.device, dtype=self.mu.dtype)
        z = torch.empty_like(eps)
        for j in range(self.n_modes):   # one Cholesky per component; L[k] would build a (D, D) matrix per draw (52 GB for 12 500 draws at D = 1018)
            s = k == j
            z[s] = self.mu[j] + eps[s] @ self.L[j].T
        return z, self.log_prob(z)

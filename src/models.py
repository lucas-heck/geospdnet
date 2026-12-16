from collections.abc import Sequence
from math import ceil

import torch
from spd_learn import BiMap, LogEig
from spd_learn.functional import eigh
from spd_learn.modules import Vech
from spd_learn.modules.batchnorm import (
    frechet_mean,
    matrix_inv_sqrt,
    matrix_log,
    matrix_power,
    spd_centering,
    tangent_space_variance,
)
from torch import nn
from torch.nn import functional as F


class GeoSPDNet(nn.Module):
    """Map aligned EEG (batch, channels, samples) to class logits.

    The global branch uses the last of k expanding covariance states.
    The transition branch compares successive states. The local branch
    averages features from nonoverlapping windows aligned to the trial end.
    Select a subset with ``branches`` to reproduce the branch ablations.
    """

    def __init__(
        self,
        n_chans: int,
        n_outputs: int,
        n_times: int,
        n_filters: int = 5,
        filter_time_length: int = 50,
        local_window_samples: int = 100,
        final_layer_drop_prob: float = 0.2,
        threshold: float = 1e-3,
        branches: Sequence[str] = ("global", "transition", "local"),
        k: int = 8,
    ):
        super().__init__()
        if k < 1 or (k == 1 and "transition" in branches):
            raise ValueError("Use a positive k and at least two prefixes for transitions")
        self.n_chans, self.n_times = n_chans, n_times
        self.filter_time_length = filter_time_length
        self.endpoints = tuple(round(n_times * i / k) for i in range(1, k + 1))
        self.register_buffer("prefix_counts", torch.Tensor(self.endpoints), persistent=False)
        self.threshold = threshold
        width = n_chans * n_filters
        projection_dim = min(width, max(4, ceil(width / 3)))
        final_dim = ceil(projection_dim / 2)

        self.conv = nn.Conv1d(n_chans, width, filter_time_length, groups=n_chans, bias=False)
        self.norm = nn.BatchNorm1d(width)
        self.local_branch = LocalCovariancePool(
            projection_dim, final_dim, local_window_samples, threshold
        )
        self.spatial_projection = BiMap(width, projection_dim, init_method="kaiming_uniform")
        self.sequence_norm = SequenceSPDBatchNorm(projection_dim)
        # The global branch maps the final expanding state to log features.
        self.global_branch = nn.Sequential(
            BiMap(projection_dim, final_dim, init_method="kaiming_uniform"),
            LogEig(upper=False, flatten=False),
            Vech(),
        )
        self.transition_branch = TransitionBranch(projection_dim, projection_dim)
        svec_dim = final_dim * (final_dim + 1) // 2
        sizes = {"global": svec_dim, "transition": projection_dim, "local": svec_dim}
        self.head = nn.Sequential(
            nn.Dropout(final_layer_drop_prob), nn.Linear(sum(sizes.values()), n_outputs)
        )
        self.branches = tuple(name for name in sizes if name in branches)
        self.branch_dims = tuple(sizes[name] for name in self.branches)
        self.keep_branches(sizes)

    def keep_branches(self, sizes: dict[str, int]) -> None:
        """Remove the branches not in ``self.branches`` from the full model.

        Every branch is built first, so an ablated model starts from the same
        weights as the full model for the branches it keeps.
        """
        columns, offset = [], 0
        for name, size in sizes.items():
            if name in self.branches:
                columns.extend(range(offset, offset + size))
            else:
                delattr(self, f"{name}_branch")
            offset += size
        if "global" not in self.branches and "transition" not in self.branches:
            del self.sequence_norm
        classifier = self.head[-1]
        classifier.weight = nn.Parameter(classifier.weight[:, columns].detach().clone())
        classifier.in_features = len(columns)

    def covariance_sequence(self, u: torch.Tensor) -> torch.Tensor:
        """Return OAS covariances with diagonal loading for expanding windows."""
        eye = torch.eye(u.shape[-2], dtype=u.dtype, device=u.device)
        covariances = expanding_covariances(u, self.endpoints, self.prefix_counts)
        states = []
        for index, end in enumerate(self.endpoints):
            cov = oas_shrinkage(covariances[:, index], end) + self.threshold * eye
            states.append((cov + cov.transpose(-1, -2)) * 0.5)
        return torch.stack(states, dim=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate global, transition and local features."""
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.n_chans, self.n_times):
            raise ValueError(f"Expected (batch, {self.n_chans}, {self.n_times})")
        z = self.norm(self.conv(F.pad(x, (self.filter_time_length - 1, 0))))
        projected = self.spatial_projection.weight[0].mT @ z
        features = []
        if {"global", "transition"}.intersection(self.branches):
            states = self.sequence_norm(self.covariance_sequence(projected))
            if "global" in self.branches:
                features.append(self.global_branch(states[:, -1]))
            if "transition" in self.branches:
                features.append(self.transition_branch(states))
        if "local" in self.branches:
            features.append(self.local_branch(projected))
        return torch.cat(features, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class TransitionBranch(nn.Module):
    """Project consecutive half-vector differences and average over transitions."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.svec = Vech()
        self.projection = nn.Linear(in_dim * (in_dim + 1) // 2, out_dim)

    def forward(self, states):
        if states.size(1) < 2:
            raise ValueError("Transitions require at least two covariance states")
        tokens = self.svec(states)
        differences = tokens[:, 1:] - tokens[:, :-1]
        return F.relu(self.projection(differences)).mean(1)


class LocalCovariancePool(nn.Module):
    """Pool log-covariances after a shared BiMap, dropping any incomplete leading window."""

    def __init__(
        self,
        in_features: int,
        final_dim: int | None = None,
        window_size_samples: int = 100,
        threshold: float = 1e-3,
    ):
        super().__init__()
        if window_size_samples < 2:
            raise ValueError("Local covariance windows must contain at least two samples")
        final_dim = in_features if final_dim is None else final_dim
        self.window_size_samples, self.final_dim = window_size_samples, final_dim
        self.threshold = threshold
        self.local_bimap = BiMap(in_features, final_dim, init_method="kaiming_uniform")
        self.svec = Vech()
        self.matrix_log = LogEig(upper=False, flatten=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, samples = x.shape
        count = samples // self.window_size_samples
        if not count:
            raise ValueError("Input is shorter than a local window")
        remainder = samples % self.window_size_samples
        blocks = (
            x[..., remainder:]
            .unfold(dimension=-1, size=self.window_size_samples, step=self.window_size_samples)
            .permute(0, 2, 1, 3)
        )
        cov = oas_shrinkage(
            sample_covariance(blocks.reshape(-1, channels, self.window_size_samples)),
            self.window_size_samples,
        )
        cov = add_diagonal(cov, self.threshold)
        compressed = add_diagonal(self.local_bimap(cov), self.threshold)
        logs = self.matrix_log(compressed).reshape(batch, count, self.final_dim, self.final_dim)
        return self.svec(logs.mean(dim=1))


class SequenceSPDBatchNorm(nn.Module):
    """Estimate mean and dispersion from the final state once per training batch.

    Apply the same congruence centering and power scaling to every prefix.
    Evaluation uses frozen running statistics.
    """

    def __init__(
        self, num_features: int, momentum: float = 0.1, n_iter: int = 1, eps: float = 1e-5
    ):
        super().__init__()
        self.momentum, self.n_iter, self.eps = momentum, n_iter, eps
        self.register_buffer("running_mean", torch.eye(num_features).unsqueeze(0))
        self.register_buffer("running_var", torch.tensor(1.0))

    def forward(self, covariances: torch.Tensor) -> torch.Tensor:
        if self.training:
            mean = frechet_mean(covariances[:, -1], max_iter=self.n_iter)
            inverse = matrix_inv_sqrt.apply(mean)
            tangent = matrix_log.apply(spd_centering(covariances[:, -1], inverse))
            variance = tangent_space_variance(tangent, torch.zeros_like(tangent[:1])).squeeze()
            # Graph replay must read the same buffers it updated on the previous batch.
            self.running_mean.copy_(running_geodesic(self.running_mean, mean, self.momentum))
            self.running_var.copy_(
                (1 - self.momentum) * self.running_var + self.momentum * variance.detach()
            )
        else:
            inverse = matrix_inv_sqrt.apply(self.running_mean)
            variance = self.running_var
        centered = spd_centering(covariances, inverse)
        normalized = matrix_power.apply(centered, 1 / (variance + self.eps).sqrt())
        return (normalized + normalized.transpose(-1, -2)) * 0.5


@torch.no_grad()
def running_geodesic(a, b, t):
    """Point at fraction t along the AIRM geodesic from a to b (running mean update)."""
    values, vectors = eigh(a)
    root = vectors @ (torch.sqrt(values)[..., None] * vectors.mT)
    inverse = vectors @ ((1.0 / torch.sqrt(values))[..., None] * vectors.mT)
    inner = inverse @ b @ inverse
    values, vectors = eigh(inner)
    step = vectors @ ((values**t)[..., None] * vectors.mT)
    return root @ step @ root


def expanding_covariances(
    x: torch.Tensor, endpoints: tuple[int, ...], counts: torch.Tensor
) -> torch.Tensor:
    """Return unbiased covariances for prefixes of (batch, channels, time).

    A common per-trial shift reduces cancellation without changing covariance.
    Each segment contributes once to the cumulative sums and Gram matrices.
    """
    if any(a >= b for a, b in zip(endpoints, endpoints[1:])):
        raise ValueError("Prefix endpoints must be strictly increasing")
    centered = x - x.mean(dim=-1, keepdim=True)
    sums, grams = [], []
    start = 0
    for end in endpoints:
        segment = centered[..., start:end]
        sums.append(segment.sum(dim=-1))
        grams.append(segment @ segment.transpose(-1, -2))
        start = end
    sums = torch.stack(sums, dim=1).cumsum(dim=1)
    grams = torch.stack(grams, dim=1).cumsum(dim=1)
    counts = counts.view(1, -1, 1, 1)
    covariances = (grams - sums.unsqueeze(-1) * sums.unsqueeze(-2) / counts) / (counts - 1)
    return (covariances + covariances.transpose(-1, -2)) * 0.5


def sample_covariance(x: torch.Tensor) -> torch.Tensor:
    """Unbiased covariance over the final sample axis."""
    centered = x - x.mean(dim=-1, keepdim=True)
    return centered @ centered.transpose(-1, -2) / (x.shape[-1] - 1)


def add_diagonal(x: torch.Tensor, value: float) -> torch.Tensor:
    """Diagonal loading: add ``value`` times the identity to each matrix."""
    return x + value * torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)


def oas_shrinkage(cov: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Oracle Approximating Shrinkage of covariance matrices towards a scaled identity."""
    p = cov.shape[-1]
    trace = torch.diagonal(cov, dim1=-2, dim2=-1).sum(dim=-1)
    trace_sq = cov.square().sum(dim=(-2, -1))
    numerator = (1.0 - 2.0 / p) * trace_sq + trace.square()
    denominator = (n_samples + 1.0 - 2.0 / p) * (trace_sq - trace.square() / p)
    alpha = (numerator / denominator.clamp_min(1e-8)).clamp(0.0, 1.0)
    target = (trace / p)[..., None, None] * torch.eye(p, device=cov.device, dtype=cov.dtype)
    return (1.0 - alpha[..., None, None]) * cov + alpha[..., None, None] * target

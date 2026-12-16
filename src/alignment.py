import numpy as np
from pyriemann.geometry.mean import mean_riemann


class RiemannianAlignment:
    """Align trials using a training reference and optional unlabeled online updates.

    Covariances are computed in float64 from (trial, channel, time) signals in
    microvolts, with diagonal loading (default 1e-4 microvolts squared).
    """

    def __init__(self, loading: float = 1e-4):
        self.loading = loading

    def covariance(self, x: np.ndarray) -> np.ndarray:
        z = x.astype(np.float64)
        z -= z.mean(-1, keepdims=True)
        cov = z @ z.swapaxes(-1, -2) / z.shape[-1]
        return (cov + cov.swapaxes(-1, -2)) * 0.5 + self.loading * np.eye(z.shape[-2])

    @staticmethod
    def inverse_sqrt(reference: np.ndarray) -> np.ndarray:
        values, vectors = np.linalg.eigh(reference)
        return (vectors * (1 / np.sqrt(values))) @ vectors.T

    def fit(self, x: np.ndarray):
        cov = self.covariance(x)
        self.reference_ = mean_riemann(cov, tol=1e-7, maxiter=200)
        self.inverse_ = self.inverse_sqrt(self.reference_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (self.inverse_ @ x.astype(np.float64)).astype(np.float32)

    def iter_online(self, x: np.ndarray, sessions: np.ndarray, eta: float = 0.06):
        """Yield each aligned trial before updating its session's reference.

        Inputs are unaligned filtered trials in acquisition order. No labels are
        used. The caller predicts the yielded trial before advancing the iterator,
        which then updates the reference and yields the next trial.
        The fitted source reference remains unchanged, including across seeds.
        """
        states = {}
        for trial, session in zip(x, sessions, strict=True):
            reference, inverse = states.get(session, (self.reference_, self.inverse_))
            yield (inverse @ trial.astype(np.float64)).astype(np.float32)
            covariance = self.covariance(trial)
            whitened = inverse @ covariance @ inverse.T
            values, vectors = np.linalg.eigh((whitened + whitened.T) * 0.5)
            # R_next = R^(1/2) (R^(-1/2) C R^(-1/2))^eta R^(1/2).
            root = reference @ inverse
            step = (vectors * values**eta) @ vectors.T
            reference = root @ step @ root.T
            reference = (reference + reference.T) * 0.5
            states[session] = reference, self.inverse_sqrt(reference)

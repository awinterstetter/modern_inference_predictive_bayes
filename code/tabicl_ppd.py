from tabicl import TabICLRegressor as _TabICLRegressor
import numpy as np
import torch as _torch

def _normalize_quantiles_shape(q, n_eval: int, n_alphas: int) -> np.ndarray:
    """Coerce quantile output to shape (n_eval, n_alphas)."""
    q = np.asarray(q, dtype=float)
    if q.shape == (n_eval, n_alphas):
        return q
    if q.shape == (n_alphas, n_eval):
        return q.T
    if q.ndim == 1 and n_eval == 1 and q.shape[0] == n_alphas:
        return q.reshape(1, -1)
    raise ValueError(
        f"Unexpected quantile output shape {q.shape}; "
        f"expected ({n_eval}, {n_alphas}) or ({n_alphas}, {n_eval})."
    )

class TabICLQuantileRegressor:
    """
    Thin wrapper around ``TabICLRegressor`` for quantile/CDF-based regression.

    Adds
    ----
    - Batch-safe ``predict_quantiles`` (avoids OOM on large test sets).
    - ``quantiles_to_cdf``  — interpolate quantiles onto an arbitrary y-grid.
    - ``predict_cdf``       — combined quantile prediction + CDF conversion.
    - ``predict_median``    — convenience single-quantile prediction.
    - ``sample``            — draw forward samples via inverse CDF.

    Parameters
    ----------
    n_estimators : int
    random_state : int
    checkpoint_version : str, optional
    device : optional — passed to TabICLRegressor
    predict_batch_size : int — test points per forward pass (avoids OOM)
    **kwargs — forwarded to TabICLRegressor
    """

    def __init__(
        self,
        n_estimators: int = 1,
        random_state: int = 42,
        checkpoint_version: str | None = None,
        device=None,
        predict_batch_size: int = 128,
        **kwargs,
    ):
        if _TabICLRegressor is None:
            raise ImportError(
                "tabicl is not installed. Install it with `pip install tabicl`."
            )
        reg_kwargs: dict = {"n_estimators": n_estimators, "random_state": random_state}
        if checkpoint_version is not None:
            reg_kwargs["checkpoint_version"] = checkpoint_version
        if device is not None:
            reg_kwargs["device"] = device
        reg_kwargs.update(kwargs)
        self.model = _TabICLRegressor(**reg_kwargs)
        self.predict_batch_size = int(predict_batch_size)

    def fit(self, X, y):
        self.model.fit(np.asarray(X), np.asarray(y))
        return self

    def predict_quantiles(self, X, alphas) -> np.ndarray:
        """
        Predict quantiles for each row of *X* at probability levels *alphas*.

        Processes *X* in batches of ``predict_batch_size`` to avoid GPU OOM.
        Applies ``np.maximum.accumulate`` along the alpha axis to guarantee
        monotonicity.

        Parameters
        ----------
        X      : (n_eval, d) array
        alphas : (A,) array-like of probability levels in (0, 1)

        Returns
        -------
        quantiles : (n_eval, A) array — monotone quantile values
        """
        X = np.asarray(X)
        alphas = np.asarray(alphas, dtype=float).ravel()
        batches = []

        for start in range(0, X.shape[0], self.predict_batch_size):
            stop = min(start + self.predict_batch_size, X.shape[0])
            X_batch = X[start:stop]
            q_batch = self.model.predict(
                X_batch,
                output_type="quantiles",
                alphas=alphas.tolist(),
            )
            q_batch = _normalize_quantiles_shape(q_batch, X_batch.shape[0], len(alphas))
            batches.append(np.maximum.accumulate(q_batch, axis=1))

            if _torch is not None and _torch.cuda.is_available():
                _torch.cuda.empty_cache()

        return np.vstack(batches)  # (n_eval, A)

    def quantiles_to_cdf(
        self,
        quantiles: np.ndarray,
        y_grid,
        alphas,
    ) -> np.ndarray:
        """
        Convert a quantile table to CDF values on *y_grid*.

        Each test point's quantile function Q(alpha) is inverted via linear
        interpolation: CDF(y) ≈ alpha such that Q(alpha) = y.

        Parameters
        ----------
        quantiles : (n_eval, A) array — from ``predict_quantiles``
        y_grid    : (K,) array — y-values at which to evaluate the CDF
        alphas    : (A,) array — probability levels matching *quantiles*

        Returns
        -------
        cdf : (K, n_eval) array — CDF values, monotone in each column
        """
        y_grid = np.asarray(y_grid, dtype=float).ravel()
        alphas = np.asarray(alphas, dtype=float).ravel()
        quantiles = np.asarray(quantiles, dtype=float)
        n_eval = quantiles.shape[0]
        cdf = np.zeros((y_grid.size, n_eval), dtype=float)

        for j in range(n_eval):
            qj = np.maximum.accumulate(quantiles[j])
            cdf[:, j] = np.interp(y_grid, qj, alphas, left=0.0, right=1.0)
            cdf[:, j] = np.maximum.accumulate(cdf[:, j])

        return cdf  # (K, n_eval)

    def predict_cdf(self, X, y_grid, alphas) -> np.ndarray:
        """
        Predict the conditional CDF on *y_grid* for each row of *X*.

        Combines ``predict_quantiles`` and ``quantiles_to_cdf``.

        Returns
        -------
        cdf : (K, n_eval) array — ready for ``martingale.get_posterior``
        """
        quantiles = self.predict_quantiles(X, alphas)
        return self.quantiles_to_cdf(quantiles, y_grid, alphas)

    def predict_median(self, X) -> np.ndarray:
        """Return the predicted median for each row of *X*."""
        return self.predict_quantiles(X, [0.5])[:, 0]

    def sample(self, X, n_samples: int, alphas, random_state: int = 0) -> np.ndarray:
        """
        Draw *n_samples* forward samples for each row of *X* via inverse CDF.

        Parameters
        ----------
        X         : (n_eval, d) array
        n_samples : int
        alphas    : (A,) probability levels
        random_state : int

        Returns
        -------
        draws : (n_samples, n_eval) array
        """
        X = np.asarray(X)
        alphas = np.asarray(alphas, dtype=float).ravel()
        quantiles = self.predict_quantiles(X, alphas)
        rng = np.random.default_rng(random_state)
        u = rng.uniform(low=alphas[0], high=alphas[-1], size=(n_samples, X.shape[0]))
        draws = np.empty((n_samples, X.shape[0]), dtype=float)
        for j in range(X.shape[0]):
            draws[:, j] = np.interp(u[:, j], alphas, quantiles[j])
        return draws  # (n_samples, n_eval)
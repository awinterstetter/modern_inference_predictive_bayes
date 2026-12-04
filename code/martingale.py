# code heavily borrows from this website https://anonymous.4open.science/r/UQ_for_PFNs


import numpy as np
import pyvinecopulib as pv

DEFAULT_B_POSTSAMPLES = 50
DEFAULT_T_FWDSAMPLES = 50
DEFAULT_RHO = 0.99
DEFAULT_BIAS_INFLATION = 1.1
FONG_ALPHA_C = 2.0
FONG_ALPHA_BETA = 1.0

def get_posterior(
    y_grid: np.ndarray,
    n_context: int,
    B_chains: int,
    T_fwdsamples: int,
    P0_cdf: np.ndarray,
    rho: float,
    seed: int,
    alpha_schedule=None,
    alpha_dimension: int | None = None,
    shared_uniform: bool = True,
    use_blowup: bool = True,
    alpha_bias_inflation: float = DEFAULT_BIAS_INFLATION,
):
    P0_cdf = np.asarray(P0_cdf, dtype=float)
    K, n_eval = P0_cdf.shape
    support = np.asarray(y_grid).ravel()

    if alpha_schedule is None:
        if alpha_dimension is None:
            raise ValueError(
                "alpha_dimension is required when alpha_schedule is omitted; "
                "get_posterior no longer assumes d=1."
            )
        if alpha_dimension <= 0:
            raise ValueError(f"alpha_dimension must be positive, got {alpha_dimension}")
    if alpha_bias_inflation <= 0:
        raise ValueError(
            "alpha_bias_inflation must be positive, got "
            f"{alpha_bias_inflation}"
        )

    rho_arr = np.array([[float(rho)]], dtype="float64")
    cop = pv.Bicop(family=pv.BicopFamily.gaussian, rotation=0, parameters=rho_arr)
    eps = 1e-6

    N = T_fwdsamples + n_context
    ysim_all = np.zeros((n_eval, N, B_chains))
    PN_all = np.zeros((n_eval, K, B_chains))

    if use_blowup and alpha_dimension is not None:
        alpha_blowup = blowup_integral(
            n_context,
            alpha_dimension,
            T_fwdsamples,
            bias_inflation=alpha_bias_inflation,
        )
    else:
        alpha_blowup = 1.0

    if alpha_schedule is None:
        alpha_schedule = learning_rate(
            alpha_dimension,
            kind="default",
            bias_inflation=alpha_bias_inflation,
        )

    for b in range(B_chains):
        np.random.seed(seed + b)
        cdf_b = np.clip(P0_cdf.T.copy(), eps, 1.0 - eps)  # (n_eval, K)
        ysim = np.zeros((n_eval, N))

        for i in range(n_context + 1, N):
            alpha = alpha_schedule(i)

            alpha = alpha * alpha_blowup
            alpha = np.minimum(alpha, 1.0)
            if shared_uniform:
                u_val = np.random.uniform()
                u2 = np.full((n_eval, K), u_val)  
            else:
                u_vals = np.random.uniform(size=n_eval)
                u2 = np.repeat(u_vals[:, None], K, axis=1)

            u = np.stack([np.clip(cdf_b, eps, 1.0 - eps), np.clip(u2, eps, 1.0 - eps)], axis=-1).reshape(-1, 2)
            h = cop.hfunc2(u).reshape(n_eval, K)
            cdf_b = (1 - alpha) * cdf_b + alpha * h
            cdf_b /= np.maximum(np.max(cdf_b, axis=1, keepdims=True), eps)
            cdf_b = np.clip(cdf_b, eps, 1.0 - eps)

            if shared_uniform:
                idx = np.array([np.searchsorted(cdf_b[j], u_val) for j in range(n_eval)])
                idx = np.clip(idx, 0, K - 1)[:, None]
            else:
                idx = np.searchsorted(cdf_b, u_vals[:, None])
                idx = np.clip(idx, 0, K - 1)

            ysim[:, i] = support[idx].squeeze()

        ysim_all[:, :, b] = ysim
        PN_all[:, :, b] = cdf_b

    return [{"ysim": ysim_all[j], "PN": PN_all[j]} for j in range(n_eval)]


def blowup_integral(
    n,
    d,
    N,
    bias_inflation: float = DEFAULT_BIAS_INFLATION,
):
    if bias_inflation <= 0:
        raise ValueError("bias_inflation must be positive")
    beta = 0.5 + 2.0 / (bias_inflation * d + 4.0)
    return 1.0 / np.sqrt(1.0 - (1.0 + N / n) ** (-(2.0 * beta - 1.0)))


def learning_rate(d=None, kind="default", bias_inflation=1.1):
    """Return alpha(i) = C * (i + 1)^(-beta) for the chosen schedule."""
    if kind == "default":
        if d is None or d <= 0:
            raise ValueError("default schedule needs a positive d")
        beta = 0.5 + 2.0 / (bias_inflation * d + 4.0)
    elif kind == "fong":
        beta = 1.0
    else:
        raise ValueError(f"unknown schedule: {kind}")
    C = 2.0 ** beta                      # alpha_1 = 1 for both schedules
    return lambda i: C * (i + 1) ** (-beta)

def median_intervals_from_resamples(
    res_list: list[dict],
    y_grid: np.ndarray,
    lo: float = 5.0,
    hi: float = 95.0,
):
    y_grid_1d = np.asarray(y_grid).ravel()
    out = []
    for entry in res_list:
        # entry["PN"] shape: (K, B_postsamples)
        medians = [
            np.interp(0.5, entry["PN"][:, b], y_grid_1d)
            for b in range(entry["PN"].shape[1])
        ]
        out.append(np.percentile(medians, [lo, hi]))
    return np.stack(out)  # (n_eval, 2)

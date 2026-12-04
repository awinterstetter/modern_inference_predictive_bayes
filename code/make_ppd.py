import argparse
import numpy as np
from simulation import simulate, X_RANGE
from tabicl_ppd import TabICLQuantileRegressor

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=200)
p.add_argument("--n-test", type=int, default=100)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--out", required=True)
args = p.parse_args()

rng = np.random.default_rng(args.seed)
x, y, B, theta = simulate(args.n, rng)                   # same DGP as the Optimal panel
x_test = np.linspace(*X_RANGE, args.n_test)

alphas = np.linspace(0.01, 0.99, 99)                     # quantile levels describing the PPD
reg = TabICLQuantileRegressor(n_estimators=2, random_state=args.seed)   # paper: n_estimators=2
reg.fit(x.reshape(-1, 1), y)

Q = reg.predict_quantiles(x_test.reshape(-1, 1), alphas)          # (n_test, 99)
y_grid = np.linspace(Q.min() - 1, Q.max() + 1, 400)
cdf = reg.quantiles_to_cdf(Q, y_grid, alphas)                      # (400, n_test) = P0 per test x

np.savez(args.out, x_train=x, y_train=y, theta=theta, x_test=x_test,
         alphas=alphas, quantiles=Q, y_grid=y_grid, cdf=cdf)

"""Part 2: aggregation of experts - Hedge and Fixed-Share over a pool of RLS experts.

Pipeline:
    8 RLS experts (p = 5, memory m = 5..1000 hours -> r = 1 - 1/m), run online from 1 Jan 2020
    -> forecasts F_k (T x 8) for each horizon k
    -> Fixed-Share aggregation with squared loss for every (eta, alpha) (no tuning step);
       alpha = 0 is plain Hedge (exponentially weighted average, no sharing)
    -> score on the last 80% (same test hours as Part 1), reported as MAE
    -> save outputs/agg_results.csv, agg_pred.csv
Tables and figures are made in notebooks/03_aggregation.ipynb (weights are recomputed
there with fixed_share for the chosen (eta, alpha) pairs).

Run from the project folder:  python aggregate.py
"""
import numpy as np
import pandas as pd

from bristol import load_bristol
from online import features, run_online, errors, TUNE_FRAC
from algorithms.rls import RLS

# ---------------------------------------------------------------- settings
P = 5                                                    # basis functions for every expert
MEMORY = [5, 10, 20, 50, 100, 200, 500, 1000]            # hours; Part 1 grid up to 1000, m = 2 dropped (memory < p)
EXPERTS = {f"RLS m={m}": 1 - 1 / m for m in MEMORY}      # name -> forgetting factor r
KS = (1, 5, 10)                                          # horizons
B = 40.0                                                 # forecasts clipped to [-B, B] degC (fixed in advance)
ETA_THEORY = 1 / (8 * B ** 2)                            # squared loss is eta-exp-concave for eta <= 1/(8B^2)
ETAS = [ETA_THEORY, 0.01, 0.1, 1]                        # learning rates, all reported (none selected)
ALPHAS = [0, 1e-4, 5e-4, 1e-3, 1e-2, 5e-2]               # sharing rates; 0 = plain Hedge, 5e-4 ~ 1/(one season in hours)


# ---------------------------------------------------------------- experts
def expert_forecasts(s, ks=KS):
    """Run every expert once through the whole series.

    Returns {k: F}, where F is a T x N array and F[t, j] is expert j's forecast
    of y_t, made at time t - k (NaN for the first k hours).
    """
    X = features(s, P)
    y = s.to_numpy()
    cols = {k: [] for k in ks}
    for name, r in EXPERTS.items():
        preds = run_online(RLS(P, r=r), X, y, ks)        # one pass gives every k
        for k in ks:
            cols[k].append(preds[k])
    return {k: np.column_stack(cols[k]) for k in ks}


# ---------------------------------------------------------------- aggregation
def fixed_share(F, y, k, eta, alpha=0.0, B=B):
    """Fixed-Share aggregation of N experts with squared loss, online.

    Inputs:
        F     : T x N array, F[t, j] = expert j's forecast of y_t, made at time t - k
                (rows t < k are NaN: no forecast exists yet)
        y     : length-T array of observations
        k     : horizon (the error of a forecast of y_t is only known at time t)
        eta   : learning rate
        alpha : sharing rate, 0 <= alpha <= 1 (alpha = 0 is plain Hedge)
        B     : forecasts are clipped to [-B, B] before they are scored or combined

    Rule (Cesa-Bianchi et al., 2012, Algorithm 1 with eq. 5):
        loss update : v_j proportional to p_j * exp(-eta * (F[t, j] - y_t)^2)
        sharing     : p_j = alpha / N + (1 - alpha) * v_j
    Start with equal weights 1/N.

    At each time t:
        1. y_t arrives: apply the loss update and the sharing step to p
           (skip if row t has no forecasts yet)
        2. combine the experts' forecasts of y_{t+k}, i.e. row F[t + k], with p

    Returns:
        y_agg : length-T array, y_agg[t] = aggregated forecast of y_t (NaN for t < k)
        W     : T x N array, W[t] = weights used for the forecast of y_t (NaN for t < k)

    The loss update is done with log-weights and the largest one is subtracted
    before exponentiating, so nothing underflows even for large eta.
    """
    F = np.clip(F, -B, B)
    T, N = F.shape
    y_agg = np.full(T, np.nan)
    W = np.full((T, N), np.nan)
    p = np.full(N, 1.0 / N)

    with np.errstate(divide="ignore"):                     # log(0) = -inf is fine when alpha = 0
        for t in range(T):
            # 1. loss update + sharing, using the experts' forecasts of y_t
            if not np.isnan(F[t]).any():
                logv = np.log(p) - eta * (F[t] - y[t]) ** 2
                v = np.exp(logv - logv.max())              # subtract max to avoid underflow
                v /= v.sum()
                p = alpha / N + (1 - alpha) * v

            # 2. weights p -> forecast of y_{t+k}
            if t + k < T and not np.isnan(F[t + k, 0]):
                y_agg[t + k] = np.dot(p, F[t + k])
                W[t + k] = p

    return y_agg, W


def col_tag(eta, alpha):
    """Column name tag in agg_pred.csv for an (eta, alpha) pair."""
    return f"FS_eta{eta:.3g}_a{alpha:g}"


# ---------------------------------------------------------------- main
def main():
    s = load_bristol()
    y = s.to_numpy()
    T = len(y)
    n_tune = int(TUNE_FRAC * T)
    test_mask = np.arange(T) >= n_tune                   # same test hours as Part 1

    F = expert_forecasts(s)

    rows = []
    pred = {"time": s.index, "period": np.where(test_mask, "test", "tune"), "obs": y}
    for k in KS:
        # individual experts (the best one in hindsight is picked in the notebook)
        for j, m in enumerate(MEMORY):
            rows.append({"k": k, "method": f"RLS m={m}", "eta": np.nan, "alpha": np.nan,
                         **errors(y, F[k][:, j], test_mask)})
            pred[f"RLS_m{m}_k{k}"] = F[k][:, j]

        # aggregator, one run per (eta, alpha) (no tuning: every pair is reported)
        for eta in ETAS:
            for alpha in ALPHAS:
                y_agg, _ = fixed_share(F[k], y, k, eta, alpha)
                rows.append({"k": k, "method": "Hedge" if alpha == 0 else "Fixed-Share",
                             "eta": eta, "alpha": alpha, **errors(y, y_agg, test_mask)})
                pred[f"{col_tag(eta, alpha)}_k{k}"] = y_agg

    pd.DataFrame(rows).to_csv("outputs/agg_results.csv", index=False)
    pd.DataFrame(pred).to_csv("outputs/agg_pred.csv", index=False)
    print("Saved outputs/agg_results.csv, outputs/agg_pred.csv")
    print("Tables and figures: notebooks/03_aggregation.ipynb")


if __name__ == "__main__":
    main()

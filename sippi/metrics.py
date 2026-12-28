import numpy as np
from scipy.stats import pearsonr, spearmanr


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = int(len(y_true))
    if n < 2:
        return {"n": n, "pcc": np.nan, "pcc_p": np.nan, "scc": np.nan, "scc_p": np.nan, "rmse": np.nan, "mae": np.nan}
    err = y_pred - y_true
    r, r_p = pearsonr(y_true, y_pred)
    rho, rho_p = spearmanr(y_true, y_pred)
    return {
        "n": n,
        "pcc": float(r),
        "pcc_p": float(r_p),
        "scc": float(rho),
        "scc_p": float(rho_p),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
    }


def bootstrap_metrics(y_true, y_pred, n_boot=1000, seed=42):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    base = compute_metrics(y_true, y_pred)
    n = len(y_true)
    if n < 3:
        return base
    rng = np.random.default_rng(seed)
    pccs, sccs, rmses, maes = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
            continue
        pccs.append(pearsonr(yt, yp)[0])
        sccs.append(spearmanr(yt, yp)[0])
        e = yp - yt
        rmses.append(np.sqrt(np.mean(e ** 2)))
        maes.append(np.mean(np.abs(e)))
    for key, vals in (("pcc", pccs), ("scc", sccs), ("rmse", rmses), ("mae", maes)):
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            base[f"{key}_ci95"] = [float(lo), float(hi)]
    return base


def dg_to_pkd_kd(dg_kcal, temp_k=298.15):
    rt = 0.00198720425864083 * temp_k
    ln10 = np.log(10.0)
    pkd = -dg_kcal / (rt * ln10)
    kd_m = 10.0 ** (-pkd)
    return float(pkd), float(kd_m)

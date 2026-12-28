import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sippi.metrics import bootstrap_metrics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUPP_DIR = os.path.join(REPO_ROOT, "results", "supplementary_data")


def _print_metrics(name, m):
    ci_pcc = f"  95% CI [{m['pcc_ci95'][0]:.3f}, {m['pcc_ci95'][1]:.3f}]" if "pcc_ci95" in m else ""
    ci_scc = f"  95% CI [{m['scc_ci95'][0]:.3f}, {m['scc_ci95'][1]:.3f}]" if "scc_ci95" in m else ""
    ci_rmse = f"  95% CI [{m['rmse_ci95'][0]:.3f}, {m['rmse_ci95'][1]:.3f}]" if "rmse_ci95" in m else ""
    print(f"=== {name} ===")
    print(f"  n      {m['n']}")
    print(f"  PCC    {m['pcc']:.4f}{ci_pcc}   p = {m['pcc_p']:.2e}")
    print(f"  SCC    {m['scc']:.4f}{ci_scc}   p = {m['scc_p']:.2e}")
    print(f"  RMSE   {m['rmse']:.4f}{ci_rmse}")
    print(f"  MAE    {m['mae']:.4f}")


def _norm_chains(val):
    return ";".join(c.strip() for c in str(val).replace(",", ";").split(";") if c.strip())


def _reproduce_benchmarks():
    summary = {}
    t4_path = os.path.join(SUPP_DIR, "Table4_Cross_Benchmark_Summary.csv")
    if os.path.exists(t4_path):
        print("Cross-Benchmark Summary (S34, E181, P33; n = 248 full / n = 243 <30%, ATLAS separate):")
        print(pd.read_csv(t4_path).to_string(index=False))
        print()

    t1_path = os.path.join(SUPP_DIR, "Table1_S34_HeadToHead.csv")
    if os.path.exists(t1_path):
        print("S34 Head-to-Head Benchmark (n = 34):")
        print(pd.read_csv(t1_path).to_string(index=False))
        print()

    t6_p33 = os.path.join(SUPP_DIR, "TableS6_P33_Prospective.csv")
    if os.path.exists(t6_p33):
        print("P33 Prospective 2024-2026 Primary Benchmark (n = 33 monovalent 1:1):")
        print(pd.read_csv(t6_p33).to_string(index=False))
        print()

    t6_p34 = os.path.join(SUPP_DIR, "TableS6_P34_Prospective.csv")
    if os.path.exists(t6_p34):
        print("P34 Prospective Sensitivity Analysis (n = 34, retaining two-site 2:1 PDB 9FJG):")
        print(pd.read_csv(t6_p34).to_string(index=False))
        print()

    t9a_path = os.path.join(SUPP_DIR, "TableS9_Foldseek_Structural_Survival.csv")
    if os.path.exists(t9a_path):
        print("Foldseek-Multimer Structural Redundancy Audit (Table S9 Part A):")
        print(pd.read_csv(t9a_path).to_string(index=False))
        print()

    e181_path = os.path.join(SUPP_DIR, "unified_external_lt30_plus_atlas.csv")
    dual_path = os.path.join(SUPP_DIR, "all_282_dual_plm_with_mmseqs.csv")
    if os.path.exists(e181_path) and os.path.exists(dual_path):
        df_u = pd.read_csv(e181_path)
        df_d = pd.read_csv(dual_path)
        if {"pdb", "dG_kcal", "pass_complex_30"}.issubset(df_u.columns) and {"pdb", "y_pred_dual_50_50"}.issubset(df_d.columns):
            merged = df_u[["pdb", "dG_kcal", "pass_complex_30"]].merge(
                df_d[["pdb", "y_pred_dual_50_50"]], on="pdb", how="inner"
            )
            sub_e181 = merged[merged["pass_complex_30"] == True]
            m_e181 = bootstrap_metrics(sub_e181["dG_kcal"], sub_e181["y_pred_dual_50_50"])
            _print_metrics("E181 Strict <30% External (SIPPI, recomputed)", m_e181)
            summary["E181_SIPPI"] = m_e181
    return summary


def main():
    ap = argparse.ArgumentParser(description="Evaluate SIPPI predictions against experimental dG values or reproduce manuscript benchmarks.")
    ap.add_argument("--predictions", default=None, help="Predictions CSV from batch_predict.py.")
    ap.add_argument("--reference", default=None, help="Optional reference CSV containing dg_exp.")
    ap.add_argument("--benchmarks", action="store_true", help="Print verified benchmark summaries from results/supplementary_data/.")
    ap.add_argument("--out", default=None, help="Optional JSON path to save evaluation metrics.")
    ap.add_argument("--plot", default=None, help="Optional PNG path for predicted-vs-experimental scatter plot.")
    args = ap.parse_args()

    if args.benchmarks:
        summary = _reproduce_benchmarks()
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
        return

    if not args.predictions:
        ap.error("Provide --predictions (or use --benchmarks).")

    pred_df = pd.read_csv(args.predictions)
    if args.reference:
        ref_df = pd.read_csv(args.reference)
        pred_df = pred_df.copy()
        ref_df = ref_df.copy()
        pred_df["_ca_norm"] = pred_df["chains_a"].map(_norm_chains)
        pred_df["_cb_norm"] = pred_df["chains_b"].map(_norm_chains)
        ref_df["_ca_norm"] = ref_df["chains_a"].map(_norm_chains)
        ref_df["_cb_norm"] = ref_df["chains_b"].map(_norm_chains)
        merged = pred_df.merge(
            ref_df[["pdb", "_ca_norm", "_cb_norm", "dg_exp"]],
            on=["pdb", "_ca_norm", "_cb_norm"],
            how="inner",
            suffixes=("", "_ref"),
        )
        if "dg_exp_ref" in merged.columns:
            merged["dg_exp"] = merged["dg_exp_ref"]
    else:
        if "dg_exp" not in pred_df.columns:
            raise ValueError("No dg_exp column in predictions CSV; supply --reference.")
        merged = pred_df

    metrics = bootstrap_metrics(merged["dg_exp"].values, merged["dg_pred"].values)
    _print_metrics("SIPPI Evaluation", metrics)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        y_t = merged["dg_exp"].values
        y_p = merged["dg_pred"].values
        lo = min(float(np.min(y_t)), float(np.min(y_p))) - 1.0
        hi = max(float(np.max(y_t)), float(np.max(y_p))) + 1.0
        fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=300)
        ax.plot([lo, hi], [lo, hi], "--", color="#888888", lw=1.0)
        ax.scatter(y_t, y_p, s=36, color="#6A8C56", edgecolor="#1F2421", linewidth=0.5)
        ax.set_xlabel("Experimental dG (kcal/mol)")
        ax.set_ylabel("Predicted dG (kcal/mol)")
        ax.set_title(f"SIPPI (n={metrics['n']}, R={metrics['pcc']:.3f}, MAE={metrics['mae']:.2f})")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()

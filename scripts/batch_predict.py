import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sippi.featurize import featurize_complex
from sippi.inference import DEFAULT_ENSEMBLE_PATH, SIPPIPredictor


def _find_structure(pdb_dir, pdb_id):
    for ext in (".pdb", ".cif", ".mmcif"):
        for cand in (pdb_id, pdb_id.upper(), pdb_id.lower()):
            path = os.path.join(pdb_dir, cand + ext)
            if os.path.exists(path):
                return path
    raise FileNotFoundError(f"Structure file not found for {pdb_id} in {pdb_dir}")


def _parse_chains(val):
    return [c.strip() for c in str(val).replace(",", " ").replace(";", " ").split() if c.strip()]


def main():
    ap = argparse.ArgumentParser(description="Batch-predict protein-protein binding affinities from a CSV manifest.")
    ap.add_argument("--csv", required=True, help="Input CSV with columns: pdb, chains_a, chains_b (optional: dg_exp).")
    ap.add_argument("--pdb-dir", required=True, help="Directory containing .pdb or .cif complex structures.")
    ap.add_argument("--out", required=True, help="Output CSV path for predictions.")
    ap.add_argument("--cache-dir", default="cache", help="Directory for cached complex graphs and embeddings.")
    ap.add_argument("--checkpoint", default=DEFAULT_ENSEMBLE_PATH, help="Path to sippi_ensemble.pt.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device.")
    ap.add_argument("--no-dssp", action="store_true", help="Skip mkdssp features.")
    ap.add_argument("--allow-zero-plm", action="store_true", help="Use zero PLM embeddings for offline smoke tests.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    for col in ("pdb", "chains_a", "chains_b"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {args.csv}")

    os.makedirs(args.cache_dir, exist_ok=True)
    predictor = SIPPIPredictor(ensemble_path=args.checkpoint, device=args.device)
    rows = []

    for _, row in df.iterrows():
        pdb_id = str(row["pdb"]).strip()
        ca = _parse_chains(row["chains_a"])
        cb = _parse_chains(row["chains_b"])
        struct_path = _find_structure(args.pdb_dir, pdb_id)
        cache_key = f"{pdb_id}_{''.join(ca)}_{''.join(cb)}"
        esm2_cache = os.path.join(args.cache_dir, f"{cache_key}_esm2.npy")
        esmc_cache = os.path.join(args.cache_dir, f"{cache_key}_esmc.npy")

        esm2_emb = np.load(esm2_cache) if os.path.exists(esm2_cache) else None
        esmc_emb = np.load(esmc_cache) if os.path.exists(esmc_cache) else None

        ex = featurize_complex(
            struct_path,
            ca,
            cb,
            esm2_emb=esm2_emb,
            esmc_emb=esmc_emb,
            use_dssp=not args.no_dssp,
            device=args.device,
            allow_zero_plm=args.allow_zero_plm,
        )
        if not os.path.exists(esm2_cache) and not args.allow_zero_plm:
            np.save(esm2_cache, ex["esm2"])
        if not os.path.exists(esmc_cache) and not args.allow_zero_plm:
            np.save(esmc_cache, ex["esmc"])

        res = predictor.predict_example(ex, return_hotspots=False)
        out_row = {
            "pdb": pdb_id,
            "chains_a": ",".join(ca),
            "chains_b": ",".join(cb),
            "dg_pred": round(res["dg_sippi"], 4),
            "dg_branch1": round(res["dg_branch1"], 4),
            "dg_branch2": round(res["dg_branch2"], 4),
            "dg_branch1_std": round(res["dg_branch1_std"], 4),
            "dg_branch2_std": round(res["dg_branch2_std"], 4),
            "pkd_pred": round(res["pkd"], 4),
            "kd_m_pred": res["kd_m"],
            "n_interface_shell_res": res["n_interface_shell_res"],
        }
        if "dg_exp" in df.columns and pd.notna(row["dg_exp"]):
            out_row["dg_exp"] = float(row["dg_exp"])
        rows.append(out_row)

    out_df = pd.DataFrame(rows)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Wrote {len(out_df)} predictions to {args.out}")


if __name__ == "__main__":
    main()

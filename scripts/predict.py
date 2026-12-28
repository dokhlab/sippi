import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sippi.featurize import featurize_complex
from sippi.inference import DEFAULT_ENSEMBLE_PATH, SIPPIPredictor


def _parse_chains(val):
    return [c.strip() for c in val.replace(",", " ").split() if c.strip()]


def main():
    ap = argparse.ArgumentParser(description="Predict protein-protein binding affinity (dG, pKd, Kd) for a single complex.")
    ap.add_argument("--pdb", required=True, help="Path to input complex structure (.pdb or .cif).")
    ap.add_argument("--chains-a", required=True, help="Partner A chain IDs (e.g. A or H,L).")
    ap.add_argument("--chains-b", required=True, help="Partner B chain IDs (e.g. B or C).")
    ap.add_argument("--checkpoint", default=DEFAULT_ENSEMBLE_PATH, help="Path to sippi_ensemble.pt.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device (cpu or cuda).")
    ap.add_argument("--esm2-npy", default=None, help="Optional precomputed ESM-2 650M embeddings (.npy).")
    ap.add_argument("--esmc-npy", default=None, help="Optional precomputed ESM-C 600M embeddings (.npy).")
    ap.add_argument("--no-dssp", action="store_true", help="Skip mkdssp secondary-structure and RSA features.")
    ap.add_argument("--allow-zero-plm", action="store_true", help="Use zero PLM embeddings for offline structural smoke tests.")
    ap.add_argument("--show-branches", action="store_true", help="Print Branch 1, Branch 2, and ensemble spread.")
    ap.add_argument("--hotspots", action="store_true", help="Print top cross-interface attention hotspot residues.")
    ap.add_argument("--top-k", type=int, default=10, help="Number of hotspot residues to report.")
    ap.add_argument("--out-json", default=None, help="Optional path to save full prediction JSON.")
    args = ap.parse_args()

    chains_a = _parse_chains(args.chains_a)
    chains_b = _parse_chains(args.chains_b)
    esm2_emb = np.load(args.esm2_npy) if args.esm2_npy else None
    esmc_emb = np.load(args.esmc_npy) if args.esmc_npy else None

    ex = featurize_complex(
        args.pdb,
        chains_a,
        chains_b,
        esm2_emb=esm2_emb,
        esmc_emb=esmc_emb,
        use_dssp=not args.no_dssp,
        device=args.device,
        allow_zero_plm=args.allow_zero_plm,
    )
    predictor = SIPPIPredictor(ensemble_path=args.checkpoint, device=args.device)
    res = predictor.predict_example(ex, return_hotspots=args.hotspots, top_k=args.top_k)

    print(
        f"  {res['struct_key']}  dG = {res['dg_sippi']:+.2f} kcal/mol  "
        f"pKd = {res['pkd']:.2f}  Kd = {res['kd_m']:.2e} M  "
        f"(interface+shell residues = {res['n_interface_shell_res']})"
    )
    if args.show_branches:
        print(
            f"    Branch 1 (ESM-2 650M, n=15): {res['dg_branch1']:+.2f} +/- {res['dg_branch1_std']:.2f} kcal/mol"
        )
        print(
            f"    Branch 2 (ESM-C 600M, n=15): {res['dg_branch2']:+.2f} +/- {res['dg_branch2_std']:.2f} kcal/mol"
        )
    if args.hotspots and res.get("hotspots"):
        print("    Top cross-interface attention hotspots:")
        for h in res["hotspots"]:
            print(f"      {h['rank']:2d}. {h['residue']:12s} (Partner {h['partner']})  attn = {h['attention_score']:.4f}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sippi.data import normalize_dataset_df
from sippi.featurize import featurize_complex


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
    ap = argparse.ArgumentParser(description="Precompute 3D interface graphs and PLM embeddings for a dataset CSV.")
    ap.add_argument("--csv", required=True, help="Dataset CSV with columns: pdb, chains_a, chains_b.")
    ap.add_argument("--pdb-dir", required=True, help="Directory of .pdb or .cif files.")
    ap.add_argument("--cache-dir", required=True, help="Output directory for cached .npz graphs and embeddings.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device.")
    ap.add_argument("--no-dssp", action="store_true", help="Skip mkdssp features.")
    ap.add_argument("--allow-zero-plm", action="store_true", help="Use zero PLM embeddings for structural dry runs.")
    args = ap.parse_args()

    df = normalize_dataset_df(pd.read_csv(args.csv))
    os.makedirs(args.cache_dir, exist_ok=True)
    n_ok, n_fail = 0, 0

    for _, row in df.iterrows():
        pdb_id = str(row["pdb"]).strip()
        ca = _parse_chains(row["chains_a"])
        cb = _parse_chains(row["chains_b"])
        key = f"{pdb_id}_{''.join(ca)}_{''.join(cb)}"
        out_npz = os.path.join(args.cache_dir, f"{key}.npz")
        if os.path.exists(out_npz):
            n_ok += 1
            continue
        try:
            struct_path = _find_structure(args.pdb_dir, pdb_id)
            ex = featurize_complex(
                struct_path,
                ca,
                cb,
                use_dssp=not args.no_dssp,
                device=args.device,
                allow_zero_plm=args.allow_zero_plm,
            )
            np.savez_compressed(
                out_npz,
                x=ex["x"],
                esm2=ex["esm2"],
                esmc=ex["esmc"],
                edge_index=ex["edge_index"],
                edge_type=ex["edge_type"],
                edge_chem=ex["edge_chem"],
                edge_geo=ex["edge_geo"],
                zone=ex["zone"],
                side=ex["side"],
                n_res=np.array([ex["n_res"]], dtype=np.int64),
            )
            n_ok += 1
        except Exception as exc:
            print(f"[skip] {key}: {exc}", file=sys.stderr)
            n_fail += 1

    print(f"Preprocessed {n_ok} complexes into {args.cache_dir} ({n_fail} failed)")


if __name__ == "__main__":
    main()

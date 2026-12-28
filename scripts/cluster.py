import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sippi.data import normalize_dataset_df
from sippi.featurize import AA20, parse_structure_residues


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
    ap = argparse.ArgumentParser(description="Cluster complexes by MMseqs2 sequence identity for homology-aware splits.")
    ap.add_argument("--csv", required=True, help="Input CSV with columns: pdb, chains_a, chains_b.")
    ap.add_argument("--pdb-dir", required=True, help="Directory of .pdb or .cif files.")
    ap.add_argument("--out", required=True, help="Output CSV with added cluster_id column.")
    ap.add_argument("--min-seq-id", type=float, default=0.30, help="MMseqs2 sequence identity threshold (default: 0.30).")
    ap.add_argument("--sensitivity", type=float, default=7.5, help="MMseqs2 sensitivity parameter (default: 7.5).")
    ap.add_argument("--coverage", type=float, default=0.50, help="MMseqs2 alignment coverage threshold (default: 0.50).")
    args = ap.parse_args()

    mmseqs = shutil.which("mmseqs")
    if mmseqs is None:
        raise RuntimeError("mmseqs binary not found on PATH; install with: conda install -c bioconda mmseqs2")

    df = normalize_dataset_df(pd.read_csv(args.csv))
    with tempfile.TemporaryDirectory() as tmpdir:
        fasta_path = os.path.join(tmpdir, "complexes.fasta")
        pref = os.path.join(tmpdir, "clu")
        work = os.path.join(tmpdir, "tmp")
        os.makedirs(work, exist_ok=True)

        with open(fasta_path, "w", encoding="utf-8") as fh:
            for idx, row in df.iterrows():
                pdb_id = str(row["pdb"]).strip()
                ca = _parse_chains(row["chains_a"])
                cb = _parse_chains(row["chains_b"])
                residues = parse_structure_residues(_find_structure(args.pdb_dir, pdb_id), ca, cb)
                seq = "".join(r["one_letter"] if r["one_letter"] in AA20 else "X" for r in residues)
                fh.write(f">{idx}_{pdb_id}\n{seq}\n")

        cmd = [
            mmseqs,
            "easy-cluster",
            fasta_path,
            pref,
            work,
            "--min-seq-id",
            str(args.min_seq_id),
            "-s",
            str(args.sensitivity),
            "-c",
            str(args.coverage),
        ]
        subprocess.run(cmd, check=True)

        tsv_path = f"{pref}_cluster.tsv"
        cluster_map = {}
        with open(tsv_path, "r", encoding="utf-8") as fh:
            for line in fh:
                rep, mem = line.strip().split("\t")
                idx_mem = int(mem.split("_", 1)[0])
                cluster_map[idx_mem] = rep

    df["cluster_id"] = [cluster_map.get(i, f"singleton_{i}") for i in range(len(df))]
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Assigned {df['cluster_id'].nunique()} clusters across {len(df)} complexes -> {args.out}")


if __name__ == "__main__":
    main()

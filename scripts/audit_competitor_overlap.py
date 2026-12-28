import argparse
import os
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT_DIR = os.path.join(REPO_ROOT, "results", "competitor_overlap_audit")
LIST_DIR = os.path.join(AUDIT_DIR, "training_pdb_lists")
SPLITS_DIR = os.path.join(REPO_ROOT, "data", "splits")
SUPP_DIR = os.path.join(REPO_ROOT, "results", "supplementary_data")


def _load_pdb_txt(path):
    with open(path, "r", encoding="utf-8") as fh:
        return {line.strip().upper() for line in fh if line.strip() and not line.startswith("#")}


def _load_pdb_csv(path, col="pdb", filt=None):
    df = pd.read_csv(path)
    if filt is not None:
        df = filt(df)
    return {str(x).strip().upper() for x in df[col].dropna() if str(x).strip()}


def run_audit(out_csv=None):
    benchmarks = {
        "S34": _load_pdb_csv(os.path.join(SPLITS_DIR, "sippi_test_S34.csv")),
        "S90": _load_pdb_csv(os.path.join(SPLITS_DIR, "sippi_test_S90.csv")),
        "S79": _load_pdb_csv(os.path.join(SPLITS_DIR, "sippi_test_S79.csv")),
        "UNI194": _load_pdb_csv(os.path.join(SUPP_DIR, "unified_external_lt30_plus_atlas.csv")),
        "E181": _load_pdb_csv(
            os.path.join(SUPP_DIR, "unified_external_lt30_plus_atlas.csv"),
            filt=lambda d: d[d["pass_complex_30"] == True],
        ),
        "P33": _load_pdb_csv(
            os.path.join(SPLITS_DIR, "P34_prospective_2024_2026.csv"),
            filt=lambda d: d[d["pdb"].astype(str).str.upper() != "9FJG"],
        ),
    }

    models = [
        ("SIPPI (ours)", _load_pdb_csv(os.path.join(SPLITS_DIR, "sippi_clean_train_val.csv"))),
        ("SSIF-Affinity", _load_pdb_txt(os.path.join(LIST_DIR, "ssif_affinity.txt"))),
        ("ProAffinity-GNN", _load_pdb_txt(os.path.join(LIST_DIR, "proaffinity_gnn.txt"))),
        ("PPI-Graphomer", _load_pdb_txt(os.path.join(LIST_DIR, "ppi_graphomer.txt"))),
        ("ProBAN", _load_pdb_txt(os.path.join(LIST_DIR, "proban.txt"))),
        ("PPLM-Affinity", _load_pdb_txt(os.path.join(LIST_DIR, "pplm_affinity.txt"))),
    ]

    rows = []
    for name, train_set in models:
        row = {"predictor": name, "n_train_pdbs": len(train_set)}
        for bname, bset in benchmarks.items():
            ov = len(train_set & bset)
            pct = 100.0 * ov / max(1, len(bset))
            row[f"{bname}_overlap"] = f"{ov}/{len(bset)} ({pct:.1f}%)"
        rows.append(row)

    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False, encoding="utf-8")
    print(df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser(description="Independently verify exact PDB overlap between published predictor training lists and SIPPI benchmarks.")
    ap.add_argument("--out", default=os.path.join(AUDIT_DIR, "verified_overlap_audit.csv"), help="Output CSV path.")
    args = ap.parse_args()
    run_audit(out_csv=args.out)


if __name__ == "__main__":
    main()

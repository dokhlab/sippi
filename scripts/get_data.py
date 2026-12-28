import argparse
import csv
import gzip
import hashlib
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(REPO_ROOT, "results", "data_manifest.csv")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path=MANIFEST_PATH):
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    ok, fail = 0, 0
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rel = row["path"]
            expected = row["sha256"]
            full = os.path.join(REPO_ROOT, rel)
            if not os.path.exists(full):
                print(f"[MISSING] {rel}")
                fail += 1
                continue
            actual = sha256_file(full)
            if actual != expected:
                print(f"[MISMATCH] {rel}: expected {expected[:12]}, got {actual[:12]}")
                fail += 1
            else:
                ok += 1
    print(f"Verified {ok} files OK, {fail} failed.")
    return fail == 0


def _download_one(pdb_id, out_dir, fmt):
    pid = str(pdb_id).strip().upper()
    out_path = os.path.join(out_dir, f"{pid}.{fmt}")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return pid, "cached"
    url = f"https://files.rcsb.org/download/{pid}.{fmt}.gz"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SIPPI-Data-Fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = gzip.decompress(resp.read())
        with open(out_path, "wb") as fh:
            fh.write(raw)
        return pid, "ok"
    except Exception as exc:
        return pid, f"error: {exc}"


def download_structures(csv_path, out_dir, fmt="cif", workers=8):
    df = pd.read_csv(csv_path)
    if "pdb" in df.columns:
        pdbs = sorted({str(x).strip().upper() for x in df["pdb"].dropna() if str(x).strip()})
    elif "struct_key" in df.columns:
        pdbs = sorted({str(x).split("|")[0].strip().upper() for x in df["struct_key"].dropna()})
    else:
        raise KeyError("Input CSV must contain a 'pdb' or 'struct_key' column.")
    os.makedirs(out_dir, exist_ok=True)
    ok, cached, fail = 0, 0, 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_download_one, pid, out_dir, fmt) for pid in pdbs]
        for fut in as_completed(futs):
            pid, status = fut.result()
            if status == "ok":
                ok += 1
            elif status == "cached":
                cached += 1
            else:
                fail += 1
                print(f"[FAIL] {pid}: {status}", file=sys.stderr)
    print(f"Structures ({fmt}) in {out_dir}: {ok} downloaded, {cached} cached, {fail} failed (total {len(pdbs)}).")
    return fail == 0


def main():
    ap = argparse.ArgumentParser(description="Verify bundled SIPPI files or download RCSB structures for training and evaluation.")
    ap.add_argument("--verify", action="store_true", help="Verify SHA-256 checksums against results/data_manifest.csv.")
    ap.add_argument("--download-structures", action="store_true", help="Download RCSB PDB/mmCIF structures for all PDB IDs in --csv.")
    ap.add_argument("--csv", default=None, help="Split CSV path (e.g., data/splits/sippi_clean_train_val.csv).")
    ap.add_argument("--out-dir", default=None, help="Output directory for downloaded structures.")
    ap.add_argument("--format", choices=("cif", "pdb"), default="cif", help="Structure format to download (default: cif).")
    ap.add_argument("--workers", type=int, default=8, help="Parallel download threads (default: 8).")
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify_manifest() else 1)
    if args.download_structures:
        if not args.csv or not args.out_dir:
            ap.error("--download-structures requires --csv and --out-dir.")
        sys.exit(0 if download_structures(args.csv, args.out_dir, fmt=args.format, workers=args.workers) else 1)
    ap.print_help()


if __name__ == "__main__":
    main()

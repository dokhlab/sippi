import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sippi import data as D
from sippi import determinism as DET
from sippi.metrics import compute_metrics
from sippi.model_branch1 import SIPPINet, weighted_huber
from sippi.model_branch2 import SIPPICrossAttn3D


def _to_torch(batch, dev):
    out = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            if v.dtype == bool:
                out[k] = torch.from_numpy(v).to(dev)
            elif v.dtype.kind in "iu":
                out[k] = torch.from_numpy(v.astype(np.int64)).to(dev)
            else:
                out[k] = torch.from_numpy(v.astype(np.float32)).to(dev)
        else:
            out[k] = v
    return out


def _load_cached_example(cache_dir, key, branch):
    z = np.load(os.path.join(cache_dir, f"{key}.npz"), allow_pickle=False)
    esm_key = "esm2" if branch == "branch1" else "esmc"
    return {
        "struct_key": key,
        "n_res": int(z["n_res"][0]),
        "x": z["x"].astype(np.float32),
        "esm": z[esm_key].astype(np.float32),
        "edge_index": z["edge_index"].astype(np.int64),
        "edge_type": z["edge_type"].astype(np.int8),
        "edge_chem": z["edge_chem"].astype(np.float32),
        "edge_geo": z["edge_geo"].astype(np.float32),
        "zone": z["zone"].astype(np.int8),
        "side": z["side"].astype(np.int8),
    }


def _iter_batches(rows, cache, batch_size, shuffle, rng):
    idx = np.arange(len(rows))
    sizes = np.array([cache[rows.cache_key.iloc[i]]["n_res"] for i in idx])
    order = np.argsort(sizes, kind="stable")
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(chunks)
    for ch in chunks:
        ex = []
        for i in ch:
            r = rows.iloc[i]
            e = dict(cache[r.cache_key])
            e["y"] = float(r.dg_exp)
            e["w"] = float(r.get("weight", 1.0))
            ex.append(e)
        yield D.collate(ex)


def _eval_split(model, rows, cache, batch_size, dev):
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for b in _iter_batches(rows, cache, batch_size, False, None):
            tb = _to_torch(b, dev)
            ps.append(model(tb).cpu().numpy())
            ys.append(b["y"])
    return compute_metrics(np.concatenate(ys), np.concatenate(ps))


def _average_states(states):
    avg = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            avg[k] = sum(s[k] for s in states) / float(len(states))
        else:
            avg[k] = states[0][k].clone()
    return avg


def _build_model(branch, cfg):
    if branch == "branch1":
        return SIPPINet(
            d=cfg.get("d", 32),
            n_layers=cfg.get("n_layers", 3),
            use_spatial=True,
            use_bipartite=False,
            use_chem=False,
            use_hier=False,
            dropout=cfg.get("dropout", 0.1),
            use_esm=True,
            esm_dim=cfg.get("esm_dim", 1280),
            use_esmif=False,
        )
    return SIPPICrossAttn3D(
        d=cfg.get("d", 32),
        n_layers=cfg.get("n_layers", 3),
        dropout=cfg.get("dropout", 0.1),
        esm_dim=cfg.get("esm_dim", 1152),
        d_attn=cfg.get("d_attn", 64),
        n_heads=cfg.get("n_heads", 4),
        attn_dropout=cfg.get("attn_dropout", 0.25),
    )


def main():
    ap = argparse.ArgumentParser(description="Train SIPPI Branch 1 (ESM-2 650M) or Branch 2 (ESM-C 600M) ensemble.")
    ap.add_argument("--config", required=True, help="Path to YAML training configuration.")
    ap.add_argument("--branch", choices=("branch1", "branch2", "both"), default="both", help="Branch to train.")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    DET.enable(strict=bool(cfg.get("deterministic_strict", True)), verbose=True)
    dev = torch.device("cuda" if torch.cuda.is_available() and cfg.get("use_cuda", True) else "cpu")

    df = D.normalize_dataset_df(pd.read_csv(cfg["train_csv"]))
    df["cache_key"] = [
        f"{str(r.pdb).strip()}_{str(r.chains_a).replace(',', '').replace(';', '').strip()}_{str(r.chains_b).replace(',', '').replace(';', '').strip()}"
        for _, r in df.iterrows()
    ]
    if "weight" not in df.columns:
        df["weight"] = 1.0

    if "split" in df.columns and {"train", "val"}.issubset(set(df["split"].astype(str).str.lower())):
        sp = df["split"].astype(str).str.lower()
        tr = df[sp == "train"].reset_index(drop=True)
        va = df[sp == "val"].reset_index(drop=True)
    else:
        groups = df["cluster_id"].astype(str) if "cluster_id" in df.columns else df["cache_key"]
        rng_split = np.random.default_rng(int(cfg.get("split_seed", 0)))
        uniq = groups.unique()
        val_frac = float(cfg.get("val_fraction", 0.10))
        val_groups = set(rng_split.choice(uniq, max(1, int(val_frac * len(uniq))), replace=False))
        va = df[groups.isin(val_groups)].reset_index(drop=True)
        tr = df[~groups.isin(val_groups)].reset_index(drop=True)

    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    branches = ("branch1", "branch2") if args.branch == "both" else (args.branch,)
    seeds = [int(s) for s in cfg.get("seeds", [0, 1, 2, 100, 101, 102, 200, 201, 202, 300, 301, 302, 400, 401, 402])]
    epochs = int(cfg.get("epochs", 120))
    patience = int(cfg.get("early_stopping_patience", 20))
    batch_size = int(cfg.get("batch_size", 16))
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("weight_decay", 2e-2))
    top_k_soup = int(cfg.get("top_k_soup", 3))

    summary = {}
    for branch in branches:
        b_cfg = cfg.get(branch, {})
        cache = {k: _load_cached_example(cfg["cache_dir"], k, branch) for k in df["cache_key"].unique()}
        b_dir = os.path.join(out_dir, branch)
        os.makedirs(b_dir, exist_ok=True)
        val_maes = []

        for seed in seeds:
            DET.seed_everything(seed)
            rng = np.random.default_rng(seed)
            model = _build_model(branch, b_cfg).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

            best_mae, bad = None, 0
            top_states = []
            for _ in range(epochs):
                model.train()
                for b in _iter_batches(tr, cache, batch_size, True, rng):
                    tb = _to_torch(b, dev)
                    opt.zero_grad()
                    loss = weighted_huber(model(tb), tb["y"], tb["w"], delta=float(cfg.get("huber_delta", 1.0)))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip", 5.0)))
                    opt.step()
                sched.step()
                vs = _eval_split(model, va, cache, batch_size, dev)
                mae = vs["mae"]
                state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                top_states.append((mae, state_cpu))
                top_states.sort(key=lambda item: item[0])
                top_states = top_states[:top_k_soup]
                if best_mae is None or mae < best_mae - 1e-4:
                    best_mae, bad = mae, 0
                else:
                    bad += 1
                    if bad >= patience:
                        break

            soup_state = _average_states([st for _, st in top_states])
            model.load_state_dict(soup_state)
            final_val = _eval_split(model, va, cache, batch_size, dev)
            val_maes.append(final_val["mae"])
            torch.save(soup_state, os.path.join(b_dir, f"seed{seed}.pt"))

        summary[branch] = {"n_models": len(val_maes), "mean_val_mae": float(np.mean(val_maes))}
        print(f"[{branch}] trained {len(val_maes)} models | mean val MAE = {np.mean(val_maes):.4f} kcal/mol")

    with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()

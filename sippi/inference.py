import os
import numpy as np
import torch

from . import data as D
from .metrics import dg_to_pkd_kd
from .model_branch1 import SIPPINet
from .model_branch2 import SIPPICrossAttn3D

DEFAULT_ENSEMBLE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model",
    "sippi_ensemble.pt",
)


def _to_torch(batch, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            if v.dtype == bool:
                out[k] = torch.from_numpy(v).to(device)
            elif v.dtype.kind in "iu":
                out[k] = torch.from_numpy(v.astype(np.int64)).to(device)
            else:
                out[k] = torch.from_numpy(v.astype(np.float32)).to(device)
        else:
            out[k] = v
    return out


class SIPPIPredictor:
    def __init__(self, ensemble_path=None, device="cpu"):
        self.ensemble_path = ensemble_path or DEFAULT_ENSEMBLE_PATH
        self.device = torch.device(device)
        if not os.path.exists(self.ensemble_path):
            raise FileNotFoundError(f"SIPPI ensemble checkpoint not found: {self.ensemble_path}")
        payload = torch.load(self.ensemble_path, map_location="cpu")
        if payload.get("format") != "sippi-ensemble-v1":
            raise ValueError(f"Unsupported checkpoint format: {payload.get('format')}")
        self.branch1_cfg = payload["branch1_config"]
        self.branch2_cfg = payload["branch2_config"]
        self.branch1_names = payload["branch1_names"]
        self.branch2_names = payload["branch2_names"]

        self.branch1_models = []
        for state in payload["branch1_weights"]:
            m = SIPPINet(**self.branch1_cfg).to(self.device)
            m.load_state_dict(state)
            m.eval()
            self.branch1_models.append(m)

        self.branch2_models = []
        for state in payload["branch2_weights"]:
            m = SIPPICrossAttn3D(**self.branch2_cfg).to(self.device)
            m.load_state_dict(state)
            m.eval()
            self.branch2_models.append(m)

    def predict_example(self, ex, return_hotspots=False, top_k=10):
        ex_b1 = dict(ex)
        ex_b1["esm"] = ex["esm2"]
        b1 = _to_torch(D.collate([ex_b1]), self.device)

        ex_b2 = dict(ex)
        ex_b2["esm"] = ex["esmc"]
        b2 = _to_torch(D.collate([ex_b2]), self.device)

        p1_list = []
        p2_list = []
        attn_accum = None
        n_res = int(ex["n_res"])

        with torch.no_grad():
            for m in self.branch1_models:
                p1_list.append(float(m(b1).cpu().item()))
            for m in self.branch2_models:
                if return_hotspots:
                    pred, attn = m(b2, return_attn=True)
                    p2_list.append(float(pred.cpu().item()))
                    a = attn[0, :, :n_res, :n_res].mean(dim=0).cpu().numpy()
                    attn_accum = a if attn_accum is None else (attn_accum + a)
                else:
                    p2_list.append(float(m(b2).cpu().item()))

        dg_b1 = float(np.mean(p1_list))
        dg_b2 = float(np.mean(p2_list))
        dg_sippi = 0.5 * (dg_b1 + dg_b2)
        pkd, kd_m = dg_to_pkd_kd(dg_sippi)

        result = {
            "struct_key": ex["struct_key"],
            "n_interface_shell_res": n_res,
            "dg_branch1": dg_b1,
            "dg_branch1_std": float(np.std(p1_list)),
            "dg_branch2": dg_b2,
            "dg_branch2_std": float(np.std(p2_list)),
            "dg_sippi": dg_sippi,
            "pkd": pkd,
            "kd_m": kd_m,
            "branch1_members": p1_list,
            "branch2_members": p2_list,
        }

        if return_hotspots and attn_accum is not None:
            attn_mean = attn_accum / float(len(self.branch2_models))
            res_score = attn_mean.sum(axis=0) + attn_mean.sum(axis=1)
            labels = ex.get("residue_labels") or [f"{ex['chain_id'][i]}:{ex['auth_seq_id'][i]}" for i in range(n_res)]
            order = np.argsort(res_score)[::-1][:top_k]
            result["hotspots"] = [
                {
                    "rank": int(rk + 1),
                    "residue": labels[int(idx)],
                    "partner": "A" if int(ex["side"][int(idx)]) == 0 else "B",
                    "attention_score": float(res_score[int(idx)]),
                }
                for rk, idx in enumerate(order)
                if res_score[int(idx)] > 0.0
            ]
        return result

import numpy as np
import torch

from sippi import data as D
from sippi.model_branch1 import SIPPINet, weighted_huber
from sippi.model_branch2 import SIPPICrossAttn3D


def _dummy_batch(esm_dim):
    n = 16
    ex = {
        "struct_key": "DUMMY|A|B",
        "n_res": n,
        "x": np.zeros((n, D.N_NODE_FEAT), dtype=np.float32),
        "esm": np.random.default_rng(0).standard_normal((n, esm_dim)).astype(np.float32),
        "edge_index": np.array([[0, 1], [1, 0], [0, 8], [8, 0], [1, 9], [9, 1]], dtype=np.int64),
        "edge_type": np.array([D.EDGE_SEQ, D.EDGE_SEQ, D.EDGE_BIPARTITE, D.EDGE_BIPARTITE, D.EDGE_BIPARTITE, D.EDGE_BIPARTITE], dtype=np.int8),
        "edge_chem": np.zeros((6, D.N_EDGE_CHEM + D.N_AROM_FEAT), dtype=np.float32),
        "edge_geo": np.array([[1.0, 0.0, 0.0, 3.8], [-1.0, 0.0, 0.0, 3.8], [0.0, 5.0, 0.0, 5.0], [0.0, -5.0, 0.0, 5.0], [0.0, 6.0, 0.0, 6.0], [0.0, -6.0, 0.0, 6.0]], dtype=np.float32),
        "zone": np.ones(n, dtype=np.int8),
        "side": np.array([0] * 8 + [1] * 8, dtype=np.int8),
        "y": -9.5,
        "w": 1.0,
    }
    b = D.collate([ex])
    out = {}
    for k, v in b.items():
        if isinstance(v, np.ndarray):
            if v.dtype == bool:
                out[k] = torch.from_numpy(v)
            elif v.dtype.kind in "iu":
                out[k] = torch.from_numpy(v.astype(np.int64))
            else:
                out[k] = torch.from_numpy(v.astype(np.float32))
        else:
            out[k] = v
    return out


def test_branch1_forward_and_loss():
    b = _dummy_batch(1280)
    m = SIPPINet(d=32, n_layers=3, use_spatial=True, use_bipartite=False, use_chem=False, use_hier=False, use_esm=True, esm_dim=1280)
    pred = m(b)
    assert pred.shape == (1,)
    assert torch.isfinite(pred).all()
    loss = weighted_huber(pred, b["y"], b["w"])
    assert torch.isfinite(loss)


def test_branch2_forward_and_attention():
    b = _dummy_batch(1152)
    m = SIPPICrossAttn3D(d=32, n_layers=3, esm_dim=1152, d_attn=64, n_heads=4)
    pred, attn = m(b, return_attn=True)
    assert pred.shape == (1,)
    assert torch.isfinite(pred).all()
    assert attn.shape[0] == 1 and attn.shape[1] == 4
    assert torch.isfinite(attn).all()

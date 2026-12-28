import os
import numpy as np

ZONE_OUTSIDE, ZONE_INTERFACE, ZONE_SHELL = 0, 1, 2
N_AA = 21
N_SS = 10
N_NODE_FEAT = 58

NODE_COLS = {}
_o = 0
for _n, _k in (
    ("aa", N_AA),
    ("ss8", N_SS),
    ("zone", 2),
    ("rsa", 1),
    ("log1p_acc", 1),
    ("phi_psi", 4),
    ("break_side_mod", 3),
    ("min_dist", 1),
    ("hb_energy", 4),
    ("n_cross", 1),
    ("flags", 10),
):
    NODE_COLS[_n] = (_o, _o + _k)
    _o += _k
assert _o == N_NODE_FEAT

FLAG_NAMES = (
    "mapped",
    "rsa_valid",
    "phi_valid",
    "psi_valid",
    "hbond_valid",
    "ca_valid",
    "cb_valid",
    "sidechain_valid",
    "min_dist_finite",
    "frame_valid",
)

BUCKETS = (128, 192, 256, 384, 512, 640)
EDGE_SEQ, EDGE_SPATIAL, EDGE_BIPARTITE = 0, 1, 2

EDGE_CHEM = (
    "edge_n_hbond_sc_cand",
    "edge_n_hbond_sc_geom",
    "edge_n_hbond_bb_cand",
    "edge_n_hbond_bb_geom",
    "edge_n_hbond_bb_dssp",
    "edge_sum_energy_bb_dssp",
    "edge_n_hbond_both_src",
    "edge_n_salt_bridge",
    "edge_n_hydrophobic",
    "edge_n_aromatic",
    "edge_n_arom_cand",
    "edge_q_product",
    "edge_min_da_dist",
    "edge_min_da_valid",
)
N_EDGE_CHEM = len(EDGE_CHEM)
N_AROM_FEAT = 5


def _f(key):
    return key.replace("|", "_")


def load_target(ten, inter, key):
    f = _f(key)
    out = {}
    for g in ("nodes", "coordinates", "residue_edges", "interface_edges", "masks"):
        z = np.load(os.path.join(ten, g, f + ".npz"), allow_pickle=False)
        out[g] = {n: z[n] for n in z.files if not n.startswith("meta_")}
    z = np.load(os.path.join(inter, f + ".npz"), allow_pickle=False)
    out["inter"] = {n: z[n] for n in z.files}
    return out


def local_frames(bb, bb_valid):
    n = len(bb)
    N, CA, C = bb[:, 0, :], bb[:, 1, :], bb[:, 2, :]
    have = bb_valid[:, 0] & bb_valid[:, 1] & bb_valid[:, 2]
    R = np.tile(np.eye(3, dtype=np.float32), (n, 1, 1))
    valid = np.zeros(n, bool)
    idx = np.flatnonzero(have)
    if not len(idx):
        return R, valid
    u = N[idx] - CA[idx]
    t = C[idx] - CA[idx]
    nu = np.linalg.norm(u, axis=1, keepdims=True)
    nt = np.linalg.norm(t, axis=1, keepdims=True)
    ok = (nu[:, 0] > 1e-6) & (nt[:, 0] > 1e-6)
    u = u / np.where(nu > 1e-6, nu, 1.0)
    t = t / np.where(nt > 1e-6, nt, 1.0)
    e3 = np.cross(u, t)
    n3 = np.linalg.norm(e3, axis=1, keepdims=True)
    ok &= n3[:, 0] > 1e-6
    e3 = e3 / np.where(n3 > 1e-6, n3, 1.0)
    e1 = u
    e2 = np.cross(e3, e1)
    Rk = np.stack([e1, e2, e3], axis=2).astype(np.float32)
    sel = idx[ok]
    R[sel] = Rk[ok]
    valid[sel] = True
    return R, valid


def frame_relative(R, ca, i, j):
    d = ca[j] - ca[i]
    return np.einsum("nba,nb->na", R[i], d).astype(np.float32)


def node_features(T, keep, zone):
    zn, zc, zm = T["nodes"], T["coordinates"], T["masks"]
    k = keep
    n = len(k)
    cols = []

    aa = np.clip(zn["aa_idx"][k].astype(np.int64), 0, N_AA - 1)
    oh = np.zeros((n, N_AA), np.float32)
    oh[np.arange(n), aa] = 1.0
    cols.append(oh)

    ss = zn["ss8"][k].astype(np.int64) + 1
    ss = np.clip(ss, 0, N_SS - 1)
    oh = np.zeros((n, N_SS), np.float32)
    oh[np.arange(n), ss] = 1.0
    cols.append(oh)

    z2 = np.zeros((n, 2), np.float32)
    z2[zone[k] == ZONE_INTERFACE, 0] = 1.0
    z2[zone[k] == ZONE_SHELL, 1] = 1.0
    cols.append(z2)

    rsa_v = zm["rsa_valid"][k]
    rsa = np.nan_to_num(zn["rsa"][k], nan=0.0)
    cols.append((np.clip(rsa, 0, 1.5) * rsa_v)[:, None].astype(np.float32))
    cols.append((np.log1p(np.maximum(np.nan_to_num(zn["acc"][k]), 0)) * rsa_v)[:, None].astype(np.float32))

    pp = np.nan_to_num(zn["phi_psi_sincos"][k], nan=0.0).astype(np.float32)
    pv = zm["phi_valid"][k][:, None]
    sv = zm["psi_valid"][k][:, None]
    pp[:, 0:2] *= pv
    pp[:, 2:4] *= sv
    cols.append(pp)

    cols.append(np.stack([zn["chain_break_before"][k], zn["side"][k], zn["is_modified"][k]], axis=1).astype(np.float32))

    md = zc["min_dist_partner"][k]
    md_fin = np.isfinite(md)
    cols.append((np.where(md_fin, np.clip(md, 0, 8.0), 0.0) / 8.0)[:, None].astype(np.float32))

    hbv = zm["hbond_valid"][k]
    en = np.nan_to_num(zn["hbond"][k][:, (1, 3, 5, 7)], nan=0.0)
    cols.append((en * hbv[:, None]).astype(np.float32))

    ncb = T.get("n_cross", None)
    ncb = np.zeros(n, np.float32) if ncb is None else ncb[k].astype(np.float32)
    cols.append(ncb[:, None])

    flags = np.stack(
        [
            zm["mapped"][k],
            rsa_v,
            zm["phi_valid"][k],
            zm["psi_valid"][k],
            hbv,
            zm["ca_valid"][k],
            zm["cb_valid"][k],
            zm["sidechain_valid"][k],
            md_fin,
            T["frame_valid"][k],
        ],
        axis=1,
    ).astype(np.float32)
    cols.append(flags)

    X = np.concatenate(cols, axis=1)
    assert X.shape[1] == N_NODE_FEAT, (X.shape, N_NODE_FEAT)
    assert np.isfinite(X).all(), "non-finite node feature"
    return X


def build_example(ten, inter, key, hb_dir=None, esm_dir=None, esmif_dir=None):
    T = load_target(ten, inter, key)
    zn, zc, zi, zr = T["nodes"], T["coordinates"], T["interface_edges"], T["residue_edges"]
    n_full = len(zn["side"])
    zone = T["inter"]["zone"].astype(np.int8)

    if hb_dir is not None:
        zh = np.load(os.path.join(hb_dir, _f(key) + ".npz"), allow_pickle=False)
        T["n_cross"] = zh["n_cross_interface"]

    R, fv = local_frames(zc["backbone"], T["masks"]["backbone_valid"])
    T["frame_valid"] = fv

    keep = np.flatnonzero(zone != ZONE_OUTSIDE)
    remap = np.full(n_full, -1, np.int64)
    remap[keep] = np.arange(len(keep))

    X = node_features(T, keep, zone)
    ca = np.nan_to_num(zc["ca"], nan=0.0).astype(np.float32)

    def take(e2, etype, feat=None):
        if not len(e2):
            return (
                np.zeros((0, 2), np.int64),
                np.zeros(0, np.int8),
                None if feat is None else np.zeros((0, feat.shape[1]), np.float32),
            )
        a, b = e2[:, 0].astype(np.int64), e2[:, 1].astype(np.int64)
        m = (remap[a] >= 0) & (remap[b] >= 0)
        out = np.stack([remap[a[m]], remap[b[m]]], axis=1)
        return out, np.full(len(out), etype, np.int8), None if feat is None else feat[m]

    e_seq, t_seq, _ = take(zr["seq_edges"], EDGE_SEQ)
    e_sp, t_sp, _ = take(zr["radius_edges"], EDGE_SPATIAL)
    if len(e_sp):
        side_k = zn["side"][keep]
        same = side_k[e_sp[:, 0]] == side_k[e_sp[:, 1]]
        e_sp, t_sp = e_sp[same], t_sp[same]

    ie = zi["iface_edges"]
    chem = (
        np.stack([np.nan_to_num(T["inter"][c].astype(np.float32), nan=0.0, posinf=8.0) for c in EDGE_CHEM], axis=1)
        if len(ie)
        else np.zeros((0, N_EDGE_CHEM), np.float32)
    )
    ar = np.zeros((len(ie), N_AROM_FEAT), np.float32)
    ae = T["inter"]["arom_edge"]
    if len(ae):
        ok = ae >= 0
        if ok.any():
            order = np.argsort(T["inter"]["arom_dist"][ok])[::-1]
            tgt = ae[ok][order]
            ar[tgt, 0] = T["inter"]["arom_dist"][ok][order]
            ar[tgt, 1] = T["inter"]["arom_angle"][ok][order]
            ar[tgt, 2] = T["inter"]["arom_vert"][ok][order]
            ar[tgt, 3] = T["inter"]["arom_lat"][ok][order]
            ar[tgt, 4] = T["inter"]["arom_conf"][ok][order]
    e_bp, t_bp, f_bp = take(ie, EDGE_BIPARTITE, np.concatenate([chem, ar], axis=1))

    ei = np.concatenate([e_seq, e_sp, e_bp]) if len(keep) else np.zeros((0, 2), np.int64)
    et = np.concatenate([t_seq, t_sp, t_bp]) if len(keep) else np.zeros(0, np.int8)
    ef = np.zeros((len(ei), N_EDGE_CHEM + N_AROM_FEAT), np.float32)
    if len(f_bp):
        ef[len(e_seq) + len(e_sp) :] = f_bp

    geo = np.zeros((len(ei), 4), np.float32)
    if len(ei):
        i, j = ei[:, 0], ei[:, 1]
        ki, kj = keep[i], keep[j]
        v = frame_relative(R, ca, ki, kj)
        d = np.linalg.norm(ca[kj] - ca[ki], axis=1, keepdims=True)
        geo = np.concatenate([v, d], axis=1).astype(np.float32)
        geo *= (fv[ki] & T["masks"]["ca_valid"][ki] & T["masks"]["ca_valid"][kj])[:, None]

    esm = None
    if esm_dir is not None:
        e = np.load(os.path.join(esm_dir, _f(key) + ".npy"))
        if len(e) != n_full:
            raise ValueError(f"{key}: esm has {len(e)} rows, nodes has {n_full}")
        esm = e[keep].astype(np.float32)

    esmif = None
    if esmif_dir is not None:
        e = np.load(os.path.join(esmif_dir, _f(key) + ".npy"))
        if len(e) != n_full:
            raise ValueError(f"{key}: esmif has {len(e)} rows, nodes {n_full}")
        esmif = e[keep].astype(np.float32)

    return dict(
        struct_key=key,
        n_res=len(keep),
        esm=esm,
        esmif=esmif,
        x=X,
        edge_index=ei,
        edge_type=et,
        edge_chem=ef,
        edge_geo=geo,
        zone=zone[keep].astype(np.int8),
        side=zn["side"][keep].astype(np.int8),
        chain_id=zn["chain_id"][keep],
        auth_seq_id=zn["auth_seq_id"][keep].astype(np.int32),
        frame_valid=fv[keep],
        keep_index=keep.astype(np.int64),
    )


def bucket_of(n):
    for b in BUCKETS:
        if n <= b:
            return b
    return None


def collate(examples):
    B = len(examples)
    nmax = max(e["n_res"] for e in examples)
    b = bucket_of(nmax)
    P = nmax if b is None else b
    x = np.zeros((B, P, N_NODE_FEAT), np.float32)
    has_esm = examples[0].get("esm") is not None
    xe = np.zeros((B, P, examples[0]["esm"].shape[1]), np.float32) if has_esm else None
    has_if = examples[0].get("esmif") is not None
    xi = np.zeros((B, P, examples[0]["esmif"].shape[1]), np.float32) if has_if else None
    nm = np.zeros((B, P), bool)
    zone = np.zeros((B, P), np.int8)
    side = np.zeros((B, P), np.int8)
    ei, et, ef, eg, eb = [], [], [], [], []
    for k, e in enumerate(examples):
        n = e["n_res"]
        x[k, :n] = e["x"]
        if has_esm:
            xe[k, :n] = e["esm"]
        if has_if:
            xi[k, :n] = e["esmif"]
        nm[k, :n] = True
        zone[k, :n] = e["zone"]
        side[k, :n] = e["side"]
        if len(e["edge_index"]):
            ei.append(e["edge_index"] + k * P)
            et.append(e["edge_type"])
            ef.append(e["edge_chem"])
            eg.append(e["edge_geo"])
            eb.append(np.full(len(e["edge_index"]), k, np.int64))

    def cat(L, s, d):
        return np.concatenate(L) if L else np.zeros(s, d)

    return dict(
        x=x,
        node_mask=nm,
        zone=zone,
        side=side,
        **({"esm": xe} if has_esm else {}),
        **({"esmif": xi} if has_if else {}),
        edge_index=cat(ei, (0, 2), np.int64),
        edge_type=cat(et, (0,), np.int8),
        edge_chem=cat(ef, (0, N_EDGE_CHEM + N_AROM_FEAT), np.float32),
        edge_geo=cat(eg, (0, 4), np.float32),
        edge_batch=cat(eb, (0,), np.int64),
        n_res=np.array([e["n_res"] for e in examples], np.int64),
        pad_to=P,
        bucket=(-1 if b is None else b),
        struct_key=[e["struct_key"] for e in examples],
        y=np.array([e.get("y", np.nan) for e in examples], np.float32),
        w=np.array([e.get("w", 1.0) for e in examples], np.float32),
    )


def normalize_dataset_df(df):
    out = df.copy()
    if "chains_a" not in out.columns or "chains_b" not in out.columns:
        if "chain_a" in out.columns and "chain_b" in out.columns:
            out["chains_a"] = out["chain_a"].astype(str)
            out["chains_b"] = out["chain_b"].astype(str)
        elif "struct_key" in out.columns:
            ca, cb = [], []
            for sk in out["struct_key"].astype(str):
                parts = sk.split("|")
                if len(parts) >= 3:
                    ca.append(parts[1])
                    cb.append(parts[2])
                else:
                    raise ValueError(f"Cannot parse chains from struct_key: {sk}")
            out["chains_a"] = ca
            out["chains_b"] = cb
        else:
            raise KeyError("Dataset CSV must provide chains_a/chains_b, chain_a/chain_b, or struct_key.")
    if "pdb" not in out.columns and "struct_key" in out.columns:
        out["pdb"] = out["struct_key"].astype(str).str.split("|").str[0]
    if "dg_exp" not in out.columns:
        for col in ("dG_verified", "dG_kcal", "y_true", "dg"):
            if col in out.columns:
                out["dg_exp"] = out[col].astype(float)
                break
    if "cluster_id" not in out.columns and "group" in out.columns:
        out["cluster_id"] = out["group"].astype(str)
    return out

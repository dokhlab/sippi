import math
import os
import shutil
import subprocess
import tempfile
import numpy as np
from scipy.spatial import cKDTree

from . import data as D

AA20 = "ACDEFGHIKLMNPQRSTVWY"
SS_ALPHABET = "HBEGITSP-"

STANDARD_AA = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

MODIFIED_AA = {
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C",
    "CSD": "C", "CME": "C", "KCX": "K", "MLY": "K", "M3L": "K",
    "ALY": "K", "HYP": "P", "PCA": "E", "CGU": "E", "NEP": "H",
    "HIP": "H", "HID": "H", "HIE": "H", "ASH": "D", "GLH": "E",
    "CYX": "C",
}

TIEN_MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

INTERFACE_CUTOFF = 5.0
SHELL_CUTOFF = 8.0
SPATIAL_RADIUS = 10.0
BIPARTITE_CUTOFF = 8.0


def _parse_pdb_residues(pdb_path, allowed_chains):
    residues = []
    res_map = {}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec == "ENDMDL" and residues:
                break
            if rec not in ("ATOM", "HETATM"):
                continue
            chain = line[21].strip()
            if chain not in allowed_chains:
                continue
            altloc = line[16]
            if altloc not in (" ", "A", "1"):
                continue
            resname = line[17:20].strip().upper()
            if resname not in STANDARD_AA and resname not in MODIFIED_AA:
                continue
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            atom_name = line[12:16].strip()
            if element == "H" or (not element and atom_name.startswith("H")):
                continue
            try:
                resseq = int(line[22:26].strip())
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            icode = line[26].strip()
            key = (chain, resseq, icode)
            if key not in res_map:
                one = STANDARD_AA.get(resname, MODIFIED_AA.get(resname, "X"))
                entry = {
                    "chain": chain,
                    "resseq": resseq,
                    "icode": icode,
                    "resname": resname,
                    "one_letter": one,
                    "is_modified": resname not in STANDARD_AA,
                    "atoms": {},
                    "heavy_coords": [],
                }
                res_map[key] = entry
                residues.append(entry)
            entry = res_map[key]
            coord = np.array([x, y, z], dtype=np.float32)
            if atom_name not in entry["atoms"]:
                entry["atoms"][atom_name] = coord
            entry["heavy_coords"].append(coord)
    return residues


def _parse_cif_residues(cif_path, allowed_chains):
    try:
        import gemmi
    except ImportError as exc:
        raise ImportError("gemmi is required to parse mmCIF (.cif) files; install gemmi or provide a .pdb file") from exc
    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    residues = []
    for chain in model:
        cid = chain.name.strip()
        if cid not in allowed_chains:
            continue
        for res in chain:
            resname = res.name.strip().upper()
            if resname not in STANDARD_AA and resname not in MODIFIED_AA:
                continue
            atoms = {}
            heavy = []
            for atom in res:
                if atom.altloc not in ("\x00", " ", "A", "1"):
                    continue
                if atom.element.name == "H":
                    continue
                coord = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float32)
                if atom.name not in atoms:
                    atoms[atom.name] = coord
                heavy.append(coord)
            if not heavy:
                continue
            one = STANDARD_AA.get(resname, MODIFIED_AA.get(resname, "X"))
            icode = "" if res.seqid.icode in ("\x00", " ") else res.seqid.icode
            residues.append(
                {
                    "chain": cid,
                    "resseq": int(res.seqid.num),
                    "icode": icode,
                    "resname": resname,
                    "one_letter": one,
                    "is_modified": resname not in STANDARD_AA,
                    "atoms": atoms,
                    "heavy_coords": heavy,
                }
            )
    return residues


def parse_structure_residues(struct_path, chains_a, chains_b):
    ca_set = set(chains_a)
    cb_set = set(chains_b)
    if ca_set & cb_set:
        raise ValueError(f"Overlapping chains between partner A and B: {sorted(ca_set & cb_set)}")
    allowed = ca_set | cb_set
    ext = os.path.splitext(str(struct_path))[1].lower()
    if ext in (".cif", ".mmcif"):
        residues = _parse_cif_residues(struct_path, allowed)
    else:
        residues = _parse_pdb_residues(struct_path, allowed)
    for r in residues:
        r["side"] = 0 if r["chain"] in ca_set else 1
    if not any(r["side"] == 0 for r in residues) or not any(r["side"] == 1 for r in residues):
        raise ValueError(f"Both partners must have residues in {struct_path} (chains A={chains_a}, B={chains_b})")
    chain_order = {c: idx for idx, c in enumerate(list(chains_a) + list(chains_b))}
    residues.sort(key=lambda r: (r["side"], chain_order.get(r["chain"], 9999)))
    return residues


def _run_mkdssp(struct_path):
    mkdssp = shutil.which("mkdssp")
    if mkdssp is None:
        return {}
    out = {}
    with tempfile.NamedTemporaryFile(suffix=".dssp", delete=False) as tf:
        dssp_path = tf.name
    try:
        cmd = [mkdssp, "--output-format=dssp", str(struct_path), dssp_path]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            proc = subprocess.run([mkdssp, "-i", str(struct_path), "-o", dssp_path], capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not os.path.exists(dssp_path):
            return {}
        in_body = False
        with open(dssp_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("  #  RESIDUE"):
                    in_body = True
                    continue
                if not in_body or len(line) < 115:
                    continue
                if line[13] == "!":
                    continue
                chain = line[11].strip()
                try:
                    resseq = int(line[5:10].strip())
                except ValueError:
                    continue
                icode = line[10].strip()
                ss = line[16] if line[16] != " " else "-"
                try:
                    acc = float(line[34:38].strip())
                except ValueError:
                    acc = np.nan
                try:
                    phi = float(line[103:109].strip())
                    psi = float(line[109:115].strip())
                except ValueError:
                    phi, psi = np.nan, np.nan
                try:
                    dssp_idx = int(line[0:5].strip())
                except ValueError:
                    dssp_idx = -1
                hb = [0.0, 0.0, 0.0, 0.0]
                hb_off = [0, 0, 0, 0]
                for idx_h, ((o0, o1), (s0, s1)) in enumerate(
                    (((39, 45), (46, 50)), ((50, 56), (57, 61)), ((61, 67), (68, 72)), ((72, 78), (79, 83)))
                ):
                    try:
                        hb_off[idx_h] = int(line[o0:o1].strip())
                    except ValueError:
                        hb_off[idx_h] = 0
                    try:
                        hb[idx_h] = float(line[s0:s1].strip())
                    except ValueError:
                        hb[idx_h] = 0.0
                out[(chain, resseq, icode)] = {
                    "dssp_idx": dssp_idx,
                    "ss": ss,
                    "acc": acc,
                    "phi": phi,
                    "psi": psi,
                    "hb_e": hb,
                    "hb_off": hb_off,
                }
    finally:
        if os.path.exists(dssp_path):
            os.remove(dssp_path)
    return out


def _compute_backbone_dihedrals(bb, bb_valid, chains):
    n = len(bb)
    phi = np.full(n, np.nan, dtype=np.float32)
    psi = np.full(n, np.nan, dtype=np.float32)

    def dihedral(p0, p1, p2, p3):
        b0 = -(p1 - p0)
        b1 = p2 - p1
        b2 = p3 - p2
        b1_norm = np.linalg.norm(b1)
        if b1_norm < 1e-6:
            return np.nan
        b1 = b1 / b1_norm
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        x = np.dot(v, w)
        y = np.dot(np.cross(b1, v), w)
        return math.degrees(math.atan2(y, x))

    for i in range(n):
        if i > 0 and chains[i] == chains[i - 1]:
            if bb_valid[i - 1, 2] and bb_valid[i, 0] and bb_valid[i, 1] and bb_valid[i, 2]:
                phi[i] = dihedral(bb[i - 1, 2], bb[i, 0], bb[i, 1], bb[i, 2])
        if i + 1 < n and chains[i] == chains[i + 1]:
            if bb_valid[i, 0] and bb_valid[i, 1] and bb_valid[i, 2] and bb_valid[i + 1, 0]:
                psi[i] = dihedral(bb[i, 0], bb[i, 1], bb[i, 2], bb[i + 1, 0])
    return phi, psi


def _chain_sequences(residues):
    order = []
    seqs = {}
    idxs = {}
    for i, r in enumerate(residues):
        c = r["chain"]
        if c not in seqs:
            order.append(c)
            seqs[c] = []
            idxs[c] = []
        seqs[c].append(r["one_letter"] if r["one_letter"] in AA20 else "X")
        idxs[c].append(i)
    return [(c, "".join(seqs[c]), idxs[c]) for c in order]


def extract_esm2_embeddings(residues, device="cpu"):
    import torch

    use_hf = False
    try:
        from transformers import AutoTokenizer, EsmModel
        use_hf = True
    except ImportError:
        pass

    n_res = len(residues)
    emb = np.zeros((n_res, 1280), dtype=np.float32)

    if use_hf:
        tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
        model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D", add_pooling_layer=False).to(device).eval()

        def _embed_sub(sub_seq):
            inp = tok(sub_seq, return_tensors="pt", add_special_tokens=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            out = model(**inp)
            return out.last_hidden_state[0, 1 : len(sub_seq) + 1].float().cpu().numpy()
    else:
        try:
            import esm as fair_esm
        except ImportError as exc:
            raise ImportError(
                "transformers (recommended, pip install transformers) or fair-esm is required for ESM-2 650M embeddings, "
                "or provide precomputed embeddings via --esm2-npy."
            ) from exc
        if not hasattr(fair_esm, "pretrained"):
            raise ImportError(
                "Installed 'esm' package is the EvolutionaryScale SDK without fair-esm pretrained weights; "
                "install transformers (pip install transformers) to load facebook/esm2_t33_650M_UR50D without namespace conflicts."
            )
        model, alphabet = fair_esm.pretrained.esm2_t33_650M_UR50D()
        model = model.to(device).eval()
        batch_converter = alphabet.get_batch_converter()

        def _embed_sub(sub_seq):
            _, _, tokens = batch_converter([("chain", sub_seq)])
            out = model(tokens.to(device), repr_layers=[33])
            return out["representations"][33][0, 1 : len(sub_seq) + 1].float().cpu().numpy()

    with torch.no_grad():
        for _, seq, idxs in _chain_sequences(residues):
            if len(seq) <= 1022:
                emb[idxs] = _embed_sub(seq)
            else:
                acc = np.zeros((len(seq), 1280), dtype=np.float32)
                cnt = np.zeros((len(seq), 1), dtype=np.float32)
                step = 512
                for start in range(0, len(seq), step):
                    sub = seq[start : start + 1022]
                    rep = _embed_sub(sub)
                    acc[start : start + len(sub)] += rep
                    cnt[start : start + len(sub)] += 1.0
                    if start + 1022 >= len(seq):
                        break
                emb[idxs] = acc / np.maximum(cnt, 1.0)
    return emb


def extract_esmc_embeddings(residues, device="cpu"):
    import torch
    try:
        from esm.models.esmc import ESMC
        from esm.sdk.api import ESMProtein, LogitsConfig
    except ImportError as exc:
        raise ImportError(
            f"Failed to import esm (EvolutionaryScale SDK) for ESM-C 600M embeddings ({exc}). "
            "Install with: pip install esm httpx, or provide precomputed embeddings via --esmc-npy."
        ) from exc
    client = ESMC.from_pretrained("esmc_600m").to(device).eval()
    n_res = len(residues)
    emb = np.zeros((n_res, 1152), dtype=np.float32)
    cfg = LogitsConfig(sequence=True, return_embeddings=True)
    with torch.no_grad():
        for _, seq, idxs in _chain_sequences(residues):
            if len(seq) <= 2046:
                protein = ESMProtein(sequence=seq)
                tensor = client.encode(protein)
                out = client.logits(tensor, cfg)
                rep = out.embeddings[0, 1 : len(seq) + 1].float().cpu().numpy()
                emb[idxs] = rep
            else:
                acc = np.zeros((len(seq), 1152), dtype=np.float32)
                cnt = np.zeros((len(seq), 1), dtype=np.float32)
                for start in range(0, len(seq), 1024):
                    sub = seq[start : start + 2046]
                    protein = ESMProtein(sequence=sub)
                    tensor = client.encode(protein)
                    out = client.logits(tensor, cfg)
                    rep = out.embeddings[0, 1 : len(sub) + 1].float().cpu().numpy()
                    acc[start : start + len(sub)] += rep
                    cnt[start : start + len(sub)] += 1.0
                    if start + 2046 >= len(seq):
                        break
                emb[idxs] = acc / np.maximum(cnt, 1.0)
    return emb


def featurize_complex(
    struct_path,
    chains_a,
    chains_b,
    esm2_emb=None,
    esmc_emb=None,
    use_dssp=True,
    device="cpu",
    allow_zero_plm=False,
):
    residues = parse_structure_residues(struct_path, chains_a, chains_b)
    n = len(residues)

    bb = np.full((n, 3, 3), np.nan, dtype=np.float32)
    bb_valid = np.zeros((n, 3), dtype=bool)
    ca = np.full((n, 3), np.nan, dtype=np.float32)
    ca_valid = np.zeros(n, dtype=bool)
    cb_valid = np.zeros(n, dtype=bool)
    sc_valid = np.zeros(n, dtype=bool)
    chains = []
    side = np.zeros(n, dtype=np.int8)
    aa_idx = np.zeros(n, dtype=np.int64)
    is_mod = np.zeros(n, dtype=np.float32)
    auth_seq = np.zeros(n, dtype=np.int32)

    atoms_a, res_a = [], []
    atoms_b, res_b = [], []

    for i, r in enumerate(residues):
        chains.append(r["chain"])
        side[i] = r["side"]
        idx_aa = AA20.find(r["one_letter"])
        aa_idx[i] = idx_aa if idx_aa >= 0 else 20
        is_mod[i] = 1.0 if r["is_modified"] else 0.0
        auth_seq[i] = r["resseq"]
        amap = r["atoms"]
        for k, aname in enumerate(("N", "CA", "C")):
            if aname in amap:
                bb[i, k] = amap[aname]
                bb_valid[i, k] = True
        if "CA" in amap:
            ca[i] = amap["CA"]
            ca_valid[i] = True
        if "CB" in amap or r["one_letter"] == "G":
            cb_valid[i] = True
        if len(amap) > 4 or r["one_letter"] == "G":
            sc_valid[i] = True
        for c in r["heavy_coords"]:
            if r["side"] == 0:
                atoms_a.append(c)
                res_a.append(i)
            else:
                atoms_b.append(c)
                res_b.append(i)

    xa = np.asarray(atoms_a, dtype=np.float32)
    xb = np.asarray(atoms_b, dtype=np.float32)
    ra = np.asarray(res_a, dtype=np.int64)
    rb = np.asarray(res_b, dtype=np.int64)

    tree_a = cKDTree(xa)
    tree_b = cKDTree(xb)
    coo = tree_a.sparse_distance_matrix(tree_b, max_distance=SHELL_CUTOFF, output_type="coo_matrix")

    min_dist = np.full(n, np.inf, dtype=np.float32)
    bp_pairs = set()
    for ia, ib, dist in zip(coo.row, coo.col, coo.data):
        u, v = int(ra[ia]), int(rb[ib])
        if dist < min_dist[u]:
            min_dist[u] = dist
        if dist < min_dist[v]:
            min_dist[v] = dist
        if dist <= BIPARTITE_CUTOFF:
            bp_pairs.add((u, v))

    zone = np.zeros(n, dtype=np.int8)
    iface = min_dist < INTERFACE_CUTOFF
    zone[iface] = D.ZONE_INTERFACE
    for s_val, x_side, r_side in ((0, xa, ra), (1, xb, rb)):
        mask_if = iface & (side == s_val)
        if not mask_if.any():
            continue
        atoms_if = np.isin(r_side, np.flatnonzero(mask_if))
        if not atoms_if.any():
            continue
        near = cKDTree(x_side[atoms_if]).query_ball_point(x_side, SHELL_CUTOFF)
        hit = np.flatnonzero([len(nb) > 0 for nb in near])
        cands = np.unique(r_side[hit])
        zone[cands[zone[cands] == D.ZONE_OUTSIDE]] = D.ZONE_SHELL
    keep = np.flatnonzero(zone != D.ZONE_OUTSIDE)
    if len(keep) == 0:
        raise ValueError(f"No interface residues found within {SHELL_CUTOFF} A in {struct_path}")

    dssp_map = _run_mkdssp(struct_path) if use_dssp else {}
    phi_geo, psi_geo = _compute_backbone_dihedrals(bb, bb_valid, chains)

    ss8 = np.full(n, -1, dtype=np.int8)
    rsa = np.zeros(n, dtype=np.float32)
    acc = np.zeros(n, dtype=np.float32)
    rsa_valid = np.zeros(n, dtype=bool)
    mapped = np.zeros(n, dtype=bool)
    phi_psi = np.zeros((n, 4), dtype=np.float32)
    phi_valid = np.zeros(n, dtype=bool)
    psi_valid = np.zeros(n, dtype=bool)
    hbond = np.zeros((n, 8), dtype=np.float32)
    hbond_valid = np.zeros(n, dtype=bool)

    for i, r in enumerate(residues):
        rec = dssp_map.get((r["chain"], r["resseq"], r["icode"]))
        if rec is not None:
            mapped[i] = True
            ss8[i] = SS_ALPHABET.index(rec["ss"]) if rec["ss"] in SS_ALPHABET else -1
            if np.isfinite(rec["acc"]):
                acc[i] = rec["acc"]
                max_asa = TIEN_MAX_ASA.get(r["one_letter"], 200.0)
                rsa[i] = rec["acc"] / max_asa
                rsa_valid[i] = True
            p_val = rec["phi"] if np.isfinite(rec["phi"]) and abs(rec["phi"]) < 359.0 else phi_geo[i]
            s_val = rec["psi"] if np.isfinite(rec["psi"]) and abs(rec["psi"]) < 359.0 else psi_geo[i]
            hbond[i, 1] = rec["hb_e"][0]
            hbond[i, 3] = rec["hb_e"][1]
            hbond[i, 5] = rec["hb_e"][2]
            hbond[i, 7] = rec["hb_e"][3]
            hbond_valid[i] = True
        else:
            p_val = phi_geo[i]
            s_val = psi_geo[i]
        if np.isfinite(p_val):
            rad = math.radians(float(p_val))
            phi_psi[i, 0] = math.sin(rad)
            phi_psi[i, 1] = math.cos(rad)
            phi_valid[i] = True
        if np.isfinite(s_val):
            rad = math.radians(float(s_val))
            phi_psi[i, 2] = math.sin(rad)
            phi_psi[i, 3] = math.cos(rad)
            psi_valid[i] = True

    chain_break = np.zeros(n, dtype=np.float32)
    seq_edges = []
    for i in range(1, n):
        same_chain = chains[i] == chains[i - 1]
        close_ca = False
        if same_chain and ca_valid[i] and ca_valid[i - 1]:
            close_ca = float(np.linalg.norm(ca[i] - ca[i - 1])) <= 4.5
        if same_chain and close_ca:
            seq_edges.append((i - 1, i))
        else:
            chain_break[i] = 1.0

    R, frame_valid = D.local_frames(bb, bb_valid)

    dssp_idx_to_side = {}
    for i, r in enumerate(residues):
        rec = dssp_map.get((r["chain"], r["resseq"], r["icode"]))
        if rec is not None and rec.get("dssp_idx", -1) > 0:
            dssp_idx_to_side[rec["dssp_idx"]] = int(side[i])
    n_cross = np.zeros(n, dtype=np.float32)
    for i, r in enumerate(residues):
        rec = dssp_map.get((r["chain"], r["resseq"], r["icode"]))
        if rec is not None and rec.get("dssp_idx", -1) > 0:
            di = rec["dssp_idx"]
            cnt = 0
            for off, ene in zip(rec.get("hb_off", (0, 0, 0, 0)), rec["hb_e"]):
                if off != 0 and ene < -0.5:
                    pside = dssp_idx_to_side.get(di + off)
                    if pside is not None and pside != int(side[i]):
                        cnt += 1
            n_cross[i] = float(cnt)

    T = {
        "nodes": {
            "aa_idx": aa_idx,
            "ss8": ss8,
            "rsa": rsa,
            "acc": acc,
            "phi_psi_sincos": phi_psi,
            "chain_break_before": chain_break,
            "side": side,
            "is_modified": is_mod,
            "chain_id": np.asarray(chains),
            "auth_seq_id": auth_seq,
            "hbond": hbond,
        },
        "coordinates": {
            "ca": ca,
            "backbone": bb,
            "min_dist_partner": min_dist,
        },
        "masks": {
            "mapped": mapped,
            "rsa_valid": rsa_valid,
            "phi_valid": phi_valid,
            "psi_valid": psi_valid,
            "hbond_valid": hbond_valid,
            "ca_valid": ca_valid,
            "cb_valid": cb_valid,
            "sidechain_valid": sc_valid,
            "backbone_valid": bb_valid,
        },
        "frame_valid": frame_valid,
        "n_cross": n_cross,
    }
    X = D.node_features(T, keep, zone)

    remap = np.full(n, -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))

    e_seq = np.array([[remap[u], remap[v]] for u, v in seq_edges if remap[u] >= 0 and remap[v] >= 0], dtype=np.int64)
    if e_seq.size == 0:
        e_seq = np.zeros((0, 2), dtype=np.int64)
    t_seq = np.full(len(e_seq), D.EDGE_SEQ, dtype=np.int8)

    ca_clean = np.nan_to_num(ca, nan=0.0).astype(np.float32)
    valid_keep = [k for k in keep if ca_valid[k]]
    sp_pairs = []
    if len(valid_keep) > 1:
        vk_arr = np.asarray(valid_keep, dtype=np.int64)
        sp_tree = cKDTree(ca_clean[vk_arr])
        for p, q in sp_tree.query_pairs(SPATIAL_RADIUS):
            u, v = int(vk_arr[p]), int(vk_arr[q])
            if side[u] == side[v]:
                sp_pairs.append((remap[u], remap[v]))
    e_sp = np.asarray(sp_pairs, dtype=np.int64) if sp_pairs else np.zeros((0, 2), dtype=np.int64)
    t_sp = np.full(len(e_sp), D.EDGE_SPATIAL, dtype=np.int8)

    bp_list = [(remap[u], remap[v]) for u, v in sorted(bp_pairs) if remap[u] >= 0 and remap[v] >= 0]
    e_bp = np.asarray(bp_list, dtype=np.int64) if bp_list else np.zeros((0, 2), dtype=np.int64)
    t_bp = np.full(len(e_bp), D.EDGE_BIPARTITE, dtype=np.int8)

    ei = np.concatenate([e_seq, e_sp, e_bp], axis=0)
    et = np.concatenate([t_seq, t_sp, t_bp], axis=0)
    ef = np.zeros((len(ei), D.N_EDGE_CHEM + D.N_AROM_FEAT), dtype=np.float32)

    geo = np.zeros((len(ei), 4), dtype=np.float32)
    if len(ei):
        ki, kj = keep[ei[:, 0]], keep[ei[:, 1]]
        v = D.frame_relative(R, ca_clean, ki, kj)
        d = np.linalg.norm(ca_clean[kj] - ca_clean[ki], axis=1, keepdims=True)
        geo = np.concatenate([v, d], axis=1).astype(np.float32)
        geo *= (frame_valid[ki] & ca_valid[ki] & ca_valid[kj])[:, None]

    if esm2_emb is None:
        if allow_zero_plm:
            esm2_full = np.zeros((n, 1280), dtype=np.float32)
        else:
            esm2_full = extract_esm2_embeddings(residues, device=device)
    else:
        esm2_full = np.asarray(esm2_emb, dtype=np.float32)
        if len(esm2_full) == len(keep):
            esm2_keep = esm2_full
            esm2_full = None
        elif len(esm2_full) != n:
            raise ValueError(f"ESM-2 rows ({len(esm2_full)}) do not match residues ({n}) or kept nodes ({len(keep)})")
    if esm2_full is not None:
        esm2_keep = esm2_full[keep].astype(np.float32)

    if esmc_emb is None:
        if allow_zero_plm:
            esmc_full = np.zeros((n, 1152), dtype=np.float32)
        else:
            esmc_full = extract_esmc_embeddings(residues, device=device)
    else:
        esmc_full = np.asarray(esmc_emb, dtype=np.float32)
        if len(esmc_full) == len(keep):
            esmc_keep = esmc_full
            esmc_full = None
        elif len(esmc_full) != n:
            raise ValueError(f"ESM-C rows ({len(esmc_full)}) do not match residues ({n}) or kept nodes ({len(keep)})")
    if esmc_full is not None:
        esmc_keep = esmc_full[keep].astype(np.float32)

    key = f"{os.path.splitext(os.path.basename(str(struct_path)))[0]}|{''.join(chains_a)}|{''.join(chains_b)}"
    res_labels = [
        f"{residues[k]['chain']}:{residues[k]['resname']}{residues[k]['resseq']}{residues[k]['icode']}"
        for k in keep
    ]
    return {
        "struct_key": key,
        "n_res": int(len(keep)),
        "x": X,
        "esm2": esm2_keep,
        "esmc": esmc_keep,
        "edge_index": ei,
        "edge_type": et,
        "edge_chem": ef,
        "edge_geo": geo,
        "zone": zone[keep].astype(np.int8),
        "side": side[keep].astype(np.int8),
        "chain_id": np.asarray(chains)[keep],
        "auth_seq_id": auth_seq[keep],
        "residue_labels": res_labels,
        "dssp_mapped": bool(mapped[keep].any()),
        "frame_valid": frame_valid[keep],
        "keep_index": keep.astype(np.int64),
    }

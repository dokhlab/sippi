from pathlib import Path

import numpy as np

from sippi import data as D
from sippi.featurize import featurize_complex, parse_structure_residues

REPO_ROOT = Path(__file__).resolve().parents[1]
PDB_8K3K = REPO_ROOT / "data" / "example" / "pdbs" / "8K3K.pdb"


def test_partner_ordering_places_side_a_before_side_b():
    residues = parse_structure_residues(str(PDB_8K3K), ["D"], ["E"])
    sides = [r["side"] for r in residues]
    assert sides[0] == 0 and sides[-1] == 1
    assert sides == sorted(sides)


def test_canonical_edge_orientation_without_duplicate_reverses():
    ex = featurize_complex(
        str(PDB_8K3K),
        ["D"],
        ["E"],
        use_dssp=False,
        allow_zero_plm=True,
    )
    ei = ex["edge_index"]
    et = ex["edge_type"]
    seq_e = ei[et == D.EDGE_SEQ]
    sp_e = ei[et == D.EDGE_SPATIAL]
    bp_e = ei[et == D.EDGE_BIPARTITE]

    assert len(seq_e) > 0 and bool((seq_e[:, 0] < seq_e[:, 1]).all())
    assert len(sp_e) > 0 and bool((sp_e[:, 0] < sp_e[:, 1]).all())
    assert len(bp_e) > 0
    assert ex["x"].shape == (ex["n_res"], D.N_NODE_FEAT)
    assert np.isfinite(ex["x"]).all()
    assert ex["n_res"] == 160
    assert len(seq_e) == 143
    assert len(sp_e) == 1137
    assert len(bp_e) == 231

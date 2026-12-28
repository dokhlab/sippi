import os
import subprocess
import sys

import numpy as np

from sippi.featurize import featurize_complex
from sippi.inference import DEFAULT_ENSEMBLE_PATH, SIPPIPredictor
from sippi.metrics import bootstrap_metrics, compute_metrics, dg_to_pkd_kd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_featurize_and_predict_example_pdb():
    pdb_path = os.path.join(REPO_ROOT, "data", "example", "pdbs", "1C1Y.pdb")
    ex = featurize_complex(pdb_path, ["A"], ["B"], use_dssp=False, allow_zero_plm=True)
    assert ex["n_res"] > 20
    assert ex["x"].shape == (ex["n_res"], 58)
    assert ex["esm2"].shape == (ex["n_res"], 1280)
    assert ex["esmc"].shape == (ex["n_res"], 1152)

    predictor = SIPPIPredictor(ensemble_path=DEFAULT_ENSEMBLE_PATH, device="cpu")
    assert len(predictor.branch1_models) == 15
    assert len(predictor.branch2_models) == 15

    res = predictor.predict_example(ex, return_hotspots=True, top_k=5)
    assert np.isfinite(res["dg_sippi"])
    assert abs(res["dg_sippi"] - 0.5 * (res["dg_branch1"] + res["dg_branch2"])) < 1e-6
    assert res["kd_m"] > 0.0
    assert len(res["hotspots"]) == 5


def test_metrics_and_conversions():
    y_t = np.array([-12.0, -10.5, -9.0, -7.5, -6.0])
    y_p = np.array([-11.8, -10.2, -9.4, -7.2, -6.3])
    m = bootstrap_metrics(y_t, y_p, n_boot=50, seed=0)
    assert m["n"] == 5
    assert m["pcc"] > 0.95
    assert "pcc_ci95" in m
    pkd, kd = dg_to_pkd_kd(-10.0)
    assert 7.0 < pkd < 7.6
    assert 1e-8 < kd < 1e-7
    base = compute_metrics(y_t, y_p)
    assert abs(base["mae"] - m["mae"]) < 1e-9


def test_cli_help_flags():
    for script in ("predict.py", "batch_predict.py", "preprocess.py", "cluster.py", "train.py", "evaluate.py", "get_data.py"):
        path = os.path.join(REPO_ROOT, "scripts", script)
        proc = subprocess.run([sys.executable, path, "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"

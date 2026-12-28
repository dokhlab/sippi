import os
import yaml

import sippi
from sippi.model_branch1 import SIPPINet
from sippi.model_branch2 import CrossInterfaceAttn3D, SIPPICrossAttn3D

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_package_imports():
    assert sippi.__version__ == "1.0.0"
    assert SIPPINet is not None
    assert CrossInterfaceAttn3D is not None
    assert SIPPICrossAttn3D is not None


def test_configs_valid():
    with open(os.path.join(REPO_ROOT, "model", "model_config.yaml"), "r", encoding="utf-8") as fh:
        mcfg = yaml.safe_load(fh)
    assert mcfg["format"] == "sippi-ensemble-v1"
    assert mcfg["branch1"]["esm_dim"] == 1280
    assert mcfg["branch2"]["esm_dim"] == 1152

    with open(os.path.join(REPO_ROOT, "configs", "train_example.yaml"), "r", encoding="utf-8") as fh:
        tcfg = yaml.safe_load(fh)
    assert len(tcfg["seeds"]) == 15
    assert tcfg["deterministic_strict"] is True

# SIPPI

Predicts protein-protein binding free energy ($\Delta G$, kcal/mol), $pK_d$, and dissociation constant ($K_d$) from the 3D structure of a protein complex, together with per-residue cross-interface attention hotspot scores. An interactive open-access web server is also available at [https://sippi.dokhlab.org](https://sippi.dokhlab.org).

SIPPI combines two independent 3D graph neural branches trained with zero PDB overlap across all benchmark sets (`S34`, `S90`, `S79`, `E181`, `ATLAS`, and prospective `P33`):
- **Branch 1 (`SIPPINet`)**: SE(3)-invariant 3D interface graph network with ESM-2 (650M) residue representations (15-model ensemble).
- **Branch 2 (`SIPPICrossAttn3D`)**: 3D distance-biased cross-interface multi-head attention network with ESM-C (600M) residue representations (15-model ensemble).

## Requirements

Tested on Linux and macOS with Python 3.10+, PyTorch 2.1+, and `mkdssp` 4.4+. Exact dependencies are in `requirements.txt`. A GPU is recommended for protein language model embedding extraction and training; prediction also runs on CPU.

### Docker (recommended)

```bash
docker build -t sippi .                      # CPU
docker build -f Dockerfile.gpu -t sippi:gpu .  # CUDA 12.1

docker run --rm -v sippi-cache:/cache -v "$PWD:/work" -w /work sippi \
    python /opt/sippi/scripts/predict.py \
        --pdb data/example/pdbs/1C1Y.pdb --chains-a A --chains-b B \
        --show-branches --hotspots
```

The image includes `mkdssp` and pins all Python dependencies (`torch==2.5.1`, `esm>=3.0.0,<3.5.0`) so shared-library and dependency-resolution issues do not arise. The Docker build automatically runs `compileall`, `scripts/get_data.py --verify`, and `pytest -q`. `-v sippi-cache:/cache` persists downloaded protein language model weights between runs. Add `--gpus all` with the GPU image.

### Conda

```bash
conda env create -f environment.yml
conda activate sippi
```

Or install manually:

```bash
conda create -n sippi python=3.10 -y
conda activate sippi
pip install -r requirements.txt
conda install -c conda-forge dssp -y   # provides mkdssp
```

Check that `mkdssp` is available on your `PATH`:

```bash
mkdssp --version
```

If `mkdssp` fails to load its shared libraries, add the environment library directory:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

Protein language model weights (ESM-2 650M and ESM-C 600M) download automatically on first use.

## Repository structure

```
model/          bundled 30-checkpoint ensemble (sippi_ensemble.pt) and model_config.yaml
data/example/   example PDB complexes (1C1Y [A/B], 4Z7U [A;B;J vs G;H], 4M76 [A/B], 8K3K [D/E]) and complexes.csv
data/splits/    curated training, validation, internal, external (E181), and prospective (P33/P34) splits
results/        published benchmark predictions (including val_311_predictions.csv covering 311 structures across the 229 unique validation PDBs), summary tables, and data_manifest.csv
sippi/          library code (featurization, Branch 1, Branch 2, inference, metrics)
scripts/        command-line tools (predict, batch_predict, preprocess, cluster, train, evaluate)
configs/        training configuration template
tests/          unit and integration test suite
```

## Single-complex prediction

Provide any protein-protein complex structure (`.pdb` or `.cif`) and specify partner A and partner B chain identifiers:

```bash
python scripts/predict.py \
    --pdb data/example/pdbs/1C1Y.pdb \
    --chains-a A --chains-b B \
    --show-branches --hotspots
```

For multi-chain partners (such as antibody-antigen or TCR-pMHC complexes), separate chain IDs with commas:

```bash
python scripts/predict.py \
    --pdb data/example/pdbs/4Z7U.pdb \
    --chains-a A,B,J --chains-b G,H \
    --show-branches --hotspots
```

For the bundled post-cutoff nanobody-antigen showcase complex (`8K3K.pdb`, Partner A = chain `D`, Partner B = chain `E`):

```bash
python scripts/predict.py \
    --pdb data/example/pdbs/8K3K.pdb \
    --chains-a D --chains-b E \
    --show-branches --hotspots
```

Pass `--out-json prediction.json` to export the full prediction, branch spread, and ranked cross-interface attention hotspots. For an offline structural smoke test without downloading PLM weights, pass `--allow-zero-plm`. Note that minor per-complex shifts (mean ~0.23 kcal/mol, max ~0.50 kcal/mol, r = 0.998) can occur between `.pdb` and `.cif` inputs or across `mkdssp` versions due to slight differences in solvent accessibility and secondary-structure assignment at terminal or partially resolved residues.

## Batch prediction

Provide a CSV with one row per complex and a directory of `.pdb` or `.cif` structures (matching `data/example/complexes.csv` and Fig. S3):

```
pdb,chains_a,chains_b,dg_exp,complex_name
1C1Y,A,B,-8.08,Ras-Raf RBD
4Z7U,A;B;J,G;H,-8.16,TCR-pMHC
4M76,A,B,-8.65,C3d-CR3 Integrin
```

```bash
python scripts/batch_predict.py \
    --csv data/example/complexes.csv \
    --pdb-dir data/example/pdbs \
    --out predictions.csv
```

`predictions.csv` reports `dg_pred`, `dg_branch1`, `dg_branch2`, ensemble standard deviations, `pkd_pred`, `kd_m_pred`, and carries through `dg_exp` when present. PLM embeddings are cached under `cache/`.

## Evaluation and benchmark reproduction

Score predictions against experimental $\Delta G$ values with 1,000-bootstrap 95% confidence intervals:

```bash
python scripts/evaluate.py \
    --predictions predictions.csv \
    --reference data/example/complexes.csv \
    --out metrics.json --plot scatter.png
```

To reproduce the published benchmark tables (`S34`, `E181`, `ATLAS`, and primary `P33` plus `P34` sensitivity) directly from `results/supplementary_data/`:

```bash
python scripts/evaluate.py --benchmarks
```

## Model weights

`model/sippi_ensemble.pt` and `model/model_config.yaml` are bundled directly in this repository and archived identically on Zenodo (https://doi.org/10.5281/zenodo.25723236).

| Property | Value |
|---|---|
| file | `model/sippi_ensemble.pt` |
| size | 21,772,598 bytes (21.77 MB) |
| MD5 | `74ca10338dc958015d33e4063f4b4d67` |
| SHA-256 | `a3f19e8516e13700efc7e38e7a0bad6e3185f48d4e9d6fdbcf057d69019e1cb0` |
| contents | 15 Branch 1 + 15 Branch 2 checkpoints, format `sippi-ensemble-v1` |

Verify all bundled weights, splits, and benchmark files:

```bash
python scripts/get_data.py --verify
```

## Precomputing features and training from scratch

1. Download the RCSB mmCIF (or PDB) structures for all 2,415 homology-filtered training and validation complexes directly from RCSB:

```bash
python scripts/get_data.py \
    --download-structures \
    --csv data/splits/sippi_clean_train_val.csv \
    --out-dir data/structures \
    --format cif
```

2. Precompute 3D interface graphs and ESM-2 / ESM-C embeddings (supports both `chains_a,chains_b,dg_exp` and bundled `struct_key,dG_kcal` CSV schemas):

```bash
python scripts/preprocess.py \
    --csv data/splits/sippi_clean_train_val.csv \
    --pdb-dir data/structures \
    --cache-dir cache
```

3. Optionally cluster complexes by `<30%` sequence identity using MMseqs2 (`conda install -c bioconda mmseqs2`):

```bash
python scripts/cluster.py \
    --csv data/splits/sippi_clean_train_val.csv \
    --pdb-dir data/structures \
    --out train_clustered.csv
```

4. Train both branches (15 distinct random seeds, top-3 validation epoch weight soup):

```bash
python scripts/train.py --config configs/train_example.yaml --branch both
```

## Testing

```bash
pytest -q
```

## License

MIT — see `LICENSE`.

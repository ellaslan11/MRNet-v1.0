# MRNet (CS235)

PyTorch code layout for knee MRI **ACL** / **meniscus** classification on the MRNet-style release: CSV labels and per-exam volumes as `{split}/{plane}/{exam_id}.npy` (e.g. `train/sagittal/0000.npy`).

**Repository:** Code, label CSVs, and `splits.json` are tracked here. Local `train/` and `valid/` volume folders (large `.npy` files) are **not** committed; place them next to this README after you obtain the dataset. Checkpoint `.pt` files are ignored by default (regenerate with `train.py`).

## Environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run scripts from this directory so imports resolve (`python train.py`, `python evaluate.py`).

## CPU vs GPU

- **GPU**: If PyTorch is built with CUDA and a driver is present, `config.get_device()` returns `cuda`. Training should use the GPU for reasonable iteration time.
- **CPU**: Use `pip install torch torchvision` from [pytorch.org](https://pytorch.org) for a CPU-only wheel, or pass `--device cpu` to `train.py` / `evaluate.py`. Expect much slower training; useful for debugging imports and small smoke tests.

`train.py` and `evaluate.py` accept `--device auto|cpu|cuda`. `auto` prefers CUDA when `torch.cuda.is_available()` is true.

## Reproducibility

- Default seed is **`42`** (`config.DEFAULT_SEED`).
- Call **`config.set_seed(seed)`** at the start of each run (already done in `train.py` / `evaluate.py` via `--seed`).
- `set_seed` also sets `cudnn.deterministic = True` and `cudnn.benchmark = False` for more stable (but sometimes slower) GPU behavior. Full bitwise reproducibility on GPU is not guaranteed across all PyTorch/CUDA versions.

## Module layout

| File | Role |
|------|------|
| `config.py` | Paths, default seed, `set_seed`, `get_device` |
| `dataset.py` | `MRNetVolumeDataset` (Phase 2) |
| `models/baseline.py` | AlexNet + max-pool baseline (Phase 3) |
| `models/transformer.py` | Slice transformer (Phase 4) |
| `train.py` | Training entrypoint |
| `evaluate.py` | Metrics / ROC entrypoint |

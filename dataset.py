"""MRNet data loading: volumes, preprocessing, padding/masks, and 8:1:1 split artifact."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np

from config import DATA_DIR, DEFAULT_MAX_SLICES, DEFAULT_SEED, DEFAULT_SPATIAL_SIZE, SPLITS_JSON

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset
except (ImportError, OSError):  # OSError: broken / incomplete torch install (missing dylibs)
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

    class Dataset:  # type: ignore[no-redef]
        """Placeholder base when PyTorch cannot be imported."""

        pass


if TYPE_CHECKING:
    import torch as torch_t

    Tensor = torch_t.Tensor
else:
    Tensor = Any

OfficialSplit = Literal["train", "valid"]
SubsetName = Literal["train", "val", "test"]
TaskName = Literal["acl", "meniscus"]
NormalizeMode = Literal["per_slice_zscore", "divide_255"]

# When building with ``plane="all"``, an exam is kept only if these paths all exist.
MRNET_PLANES_ALL: tuple[str, ...] = ("axial", "coronal", "sagittal")


def _task_csv_paths(root: Path, task: TaskName) -> tuple[Path, Path]:
    return root / f"train-{task}.csv", root / f"valid-{task}.csv"


def _read_task_rows(path: Path, official_split: OfficialSplit, label_key: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as f:
        for parts in csv.reader(f):
            if not parts:
                continue
            rows.append(
                {
                    "exam_id": str(parts[0]),
                    label_key: int(parts[1]),
                    "official_split": official_split,
                }
            )
    return rows


def _volume_path(root: Path, official_split: OfficialSplit, plane: str, exam_id: str) -> Path:
    return root / official_split / plane / f"{exam_id}.npy"


def _volumes_exist(
    root: Path, official: OfficialSplit, exam_id: str, planes: tuple[str, ...] | list[str]
) -> bool:
    return all(_volume_path(root, official, pl, exam_id).is_file() for pl in planes)


def _stratified_partition(
    y: np.ndarray,
    frac_to_second: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split ``0..len(y)-1`` into two index sets so each class in ``y`` contributes about
    ``frac_to_second`` of its samples to the second set (deterministic given ``rng``).
    """
    n = len(y)
    order = np.arange(n)
    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    for k in np.unique(y):
        cls = order[y == k]
        rng.shuffle(cls)
        n_second = int(np.floor(len(cls) * frac_to_second))
        second_parts.append(cls[:n_second])
        first_parts.append(cls[n_second:])
    return np.concatenate(first_parts), np.concatenate(second_parts)


def build_stratified_splits(
    root: Path | str = DATA_DIR,
    plane: str = "all",
    seed: int = DEFAULT_SEED,
    output_path: Path | str = SPLITS_JSON,
    require_planes: Optional[tuple[str, ...] | list[str]] = None,
) -> dict[str, Any]:
    """
    Merge official train + valid index sets, keep exams with the needed volumes on disk, join
    ACL and meniscus labels, then stratify into 80% / 10% / 10% train / val / test using the four
    (ACL, meniscus) combinations as strata so the **same** exam IDs are used for both tasks.

    **Plane selection**

    - **Default** ``plane="all"``: keep only exams with a ``.npy`` for every plane in
      ``MRNET_PLANES_ALL``; one artifact works for axial / coronal / sagittal training.
    - ``plane="sagittal"`` (or ``axial`` / ``coronal``): keep exams that have a volume for that
      single plane only. The artifact's ``"plane"`` field matches that name; the dataset must use
      the same plane (use if some exams are missing other planes).
    - Pass ``require_planes=`` explicitly to override the plane list when using the shared
      artifact style (``"plane"``: ``"all"`` in JSON).

    ``official_split`` in each record is ``train`` or ``valid`` (folder under ``root``), not the
    new 8:1:1 subset name.
    """
    root = Path(root)
    out_path = Path(output_path)

    if require_planes is not None:
        planes_filter: tuple[str, ...] = tuple(require_planes)
        artifact_plane = "all"
    elif str(plane).lower() == "all":
        planes_filter = MRNET_PLANES_ALL
        artifact_plane = "all"
    else:
        planes_filter = (plane,)
        artifact_plane = plane

    train_acl, valid_acl = _task_csv_paths(root, "acl")
    train_men, valid_men = _task_csv_paths(root, "meniscus")

    acl_rows = _read_task_rows(train_acl, "train", "acl") + _read_task_rows(valid_acl, "valid", "acl")
    men_rows = _read_task_rows(train_men, "train", "meniscus") + _read_task_rows(
        valid_men, "valid", "meniscus"
    )
    men_index: dict[tuple[str, OfficialSplit], int] = {
        (r["exam_id"], r["official_split"]): r["meniscus"] for r in men_rows
    }

    rows: list[dict[str, Any]] = []
    for r in acl_rows:
        exam_id = r["exam_id"]
        official = r["official_split"]
        assert official in ("train", "valid")
        key = (exam_id, official)
        if key not in men_index:
            continue
        if not _volumes_exist(root, official, exam_id, planes_filter):
            continue
        rows.append(
            {
                "exam_id": exam_id,
                "official_split": official,
                "acl": int(r["acl"]),
                "meniscus": int(men_index[key]),
            }
        )

    if len(rows) < 10:
        raise RuntimeError(
            f"Too few exams with volumes for planes={planes_filter!r} under {root}"
        )

    # Stratify on joint label so train/val/test proportions hold per (acl, meniscus) cell.
    y = np.array([r["acl"] * 2 + r["meniscus"] for r in rows], dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx_train, idx_temp = _stratified_partition(y, 0.2, rng)
    y_temp = y[idx_temp]
    rel_val, rel_test = _stratified_partition(y_temp, 0.5, rng)
    idx_val = idx_temp[rel_val]
    idx_test = idx_temp[rel_test]

    def pack(subset: SubsetName, idx: np.ndarray) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in idx:
            rec = rows[int(i)]
            out.append(
                {
                    "exam_id": rec["exam_id"],
                    "official_split": rec["official_split"],
                    "acl": int(rec["acl"]),
                    "meniscus": int(rec["meniscus"]),
                }
            )
        return out

    artifact: dict[str, Any] = {
        "version": 1,
        "seed": seed,
        "plane": artifact_plane,
        "required_planes": list(planes_filter) if artifact_plane == "all" else None,
        "root": str(root.resolve()),
        "split_policy": (
            "merged_official_train_and_valid; stratify on 4-way (acl, meniscus); "
            "80/10/10 train/val/test"
        ),
        "subsets": {
            "train": pack("train", idx_train),
            "val": pack("val", idx_val),
            "test": pack("test", idx_test),
        },
        "counts": {
            "train": int(len(idx_train)),
            "val": int(len(idx_val)),
            "test": int(len(idx_test)),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)

    return artifact


def load_split_artifact(path: Path | str = SPLITS_JSON) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def subsample_or_pad(
    volume: np.ndarray,
    max_slices: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    ``volume``: (S, H, W). Returns ``padded`` (max_slices, H, W) and ``mask`` (max_slices,)
    float32 with 1.0 on real slices and 0.0 on padded slices.
    If S > max_slices, slices are subsampled with evenly spaced indices (inclusive ends);
    duplicate indices after rounding are allowed (repeated anatomical slices).
    """
    s = volume.shape[0]
    hw = volume.shape[1:]
    if s >= max_slices:
        idx = np.linspace(0, s - 1, max_slices, dtype=np.float64)
        idx = np.clip(np.round(idx).astype(np.int64), 0, s - 1)
        taken = volume[idx]
        mask = np.ones((max_slices,), dtype=np.float32)
        return taken, mask

    out = np.zeros((max_slices, *hw), dtype=volume.dtype)
    out[:s] = volume
    mask = np.zeros((max_slices,), dtype=np.float32)
    mask[:s] = 1.0
    return out, mask


def resize_spatial(volume: np.ndarray, spatial_size: tuple[int, int]) -> np.ndarray:
    """``volume`` (S, H, W) float or uint8 → resized (S, H2, W2) float32 (bilinear)."""
    if volume.shape[1] == spatial_size[0] and volume.shape[2] == spatial_size[1]:
        return volume.astype(np.float32, copy=False)
    if torch is None or F is None:
        raise RuntimeError(
            "Spatial resize requires PyTorch (interpolate); install torch or set spatial_size "
            "to match the on-disk volume shape."
        )
    t = torch.from_numpy(volume.astype(np.float32)).unsqueeze(1)
    t = F.interpolate(t, size=spatial_size, mode="bilinear", align_corners=False)
    return t.squeeze(1).numpy()


def normalize_slices(volume: np.ndarray, mask: np.ndarray, mode: NormalizeMode) -> np.ndarray:
    """In-place safe: returns float32 (S, H, W); padded slices (mask==0) stay zeros."""
    out = volume.astype(np.float32, copy=True)
    for i in range(volume.shape[0]):
        if mask[i] < 0.5:
            continue
        sl = out[i]
        if mode == "divide_255":
            out[i] = sl / 255.0
        elif mode == "per_slice_zscore":
            m = float(sl.mean())
            s = float(sl.std()) + 1e-6
            out[i] = (sl - m) / s
        else:
            raise ValueError(f"Unknown normalize mode: {mode}")
    return out


def preprocess_volume(
    volume_npy: np.ndarray,
    spatial_size: tuple[int, int] = DEFAULT_SPATIAL_SIZE,
    max_slices: int = DEFAULT_MAX_SLICES,
    normalize: NormalizeMode = "per_slice_zscore",
) -> tuple[Tensor, Tensor]:
    """
    Full CPU pipeline: subsample/pad → spatial resize → per-slice normalization on real slices.

    Returns:
        tensor (max_slices, 1, H, W) float32,
        mask (max_slices,) float32 {0,1}
    """
    if torch is None:
        raise RuntimeError("preprocess_volume requires PyTorch; install torch to load volumes.")
    vol, mask = subsample_or_pad(volume_npy, max_slices)
    vol = resize_spatial(vol, spatial_size)
    vol = normalize_slices(vol, mask, normalize)
    t = torch.from_numpy(vol).unsqueeze(1)
    m = torch.from_numpy(mask)
    return t, m


class MRNetVolumeDataset(Dataset):
    """
    One exam per sample. Uses ``splits.json`` (see :func:`build_stratified_splits`) for 8:1:1
    subset membership; volumes load from ``{root}/{official_split}/{plane}/{exam_id}.npy``.
    """

    def __init__(
        self,
        subset: SubsetName,
        plane: str,
        task: TaskName,
        splits_path: Path | str = SPLITS_JSON,
        root: Optional[Path] = None,
        spatial_size: tuple[int, int] = DEFAULT_SPATIAL_SIZE,
        max_slices: int = DEFAULT_MAX_SLICES,
        normalize: NormalizeMode = "per_slice_zscore",
        artifact: Optional[dict[str, Any]] = None,
    ) -> None:
        self.root = Path(root) if root is not None else DATA_DIR
        self.subset = subset
        self.plane = plane
        self.task = task
        self.spatial_size = spatial_size
        self.max_slices = max_slices
        self.normalize: NormalizeMode = normalize

        art = artifact if artifact is not None else load_split_artifact(splits_path)
        art_plane = art.get("plane")
        if art_plane != "all" and art_plane != plane:
            raise ValueError(
                f"Artifact plane {art_plane!r} does not match dataset plane {plane!r}. "
                "Use an artifact built with plane='all', or matching single-plane splits."
            )
        if art_plane == "all":
            allowed = tuple(art.get("required_planes") or MRNET_PLANES_ALL)
            if plane not in allowed:
                raise ValueError(
                    f"Dataset plane {plane!r} is not in this artifact's required_planes {allowed}."
                )
        records = art["subsets"][subset]
        self._records = records
        self.label_key = task

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> dict[str, Tensor | str]:
        if torch is None:
            raise RuntimeError("MRNetVolumeDataset requires PyTorch; install torch to load volumes.")
        rec = self._records[idx]
        exam_id = rec["exam_id"]
        official = rec["official_split"]
        path = _volume_path(self.root, official, self.plane, exam_id)
        volume = np.load(path)
        if volume.ndim != 3:
            raise ValueError(f"Expected (S,H,W) volume, got shape {volume.shape} at {path}")

        x, mask = preprocess_volume(
            volume,
            spatial_size=self.spatial_size,
            max_slices=self.max_slices,
            normalize=self.normalize,
        )
        label = float(rec[self.label_key])
        y = torch.tensor(label, dtype=torch.float32)
        return {
            "volume": x,
            "mask": mask,
            "label": y,
            "exam_id": exam_id,
        }


def _parse_build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build MRNet 8:1:1 splits.json")
    p.add_argument("--root", type=Path, default=DATA_DIR, help="Dataset root (CSV + train/valid dirs)")
    p.add_argument(
        "--plane",
        type=str,
        default="all",
        help=(
            "Default 'all': require axial+coronal+sagittal (one JSON for any plane). "
            "Or sagittal | axial | coronal — only that plane's volumes."
        ),
    )
    p.add_argument(
        "--require-planes",
        type=str,
        default="",
        help=(
            "Comma-separated planes (overrides --plane) e.g. 'axial,sagittal'. "
            "Implies a shared artifact (plane='all' in JSON)."
        ),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output", type=Path, default=SPLITS_JSON)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_build_args()
    req: Optional[tuple[str, ...]] = None
    if args.require_planes.strip():
        req = tuple(p.strip() for p in args.require_planes.split(",") if p.strip())
        if not req:
            req = None
    art = build_stratified_splits(
        root=args.root,
        plane=args.plane,
        seed=args.seed,
        output_path=args.output,
        require_planes=req,
    )
    extra = ""
    if art.get("required_planes"):
        extra = f" required_planes={art['required_planes']}"
    print(
        f"Wrote {args.output} — train={art['counts']['train']} "
        f"val={art['counts']['val']} test={art['counts']['test']} "
        f"(artifact plane={art['plane']}{extra})"
    )

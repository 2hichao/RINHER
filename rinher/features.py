"""Entity feature loading; standard upstream embs.pkl is explicitly opt-in."""
from pathlib import Path
import pickle
import numpy as np
import torch


def load_features(root: Path, entities: set[str], *, trust_pickle: bool = False,
                  missing: str = "error") -> tuple[dict[str, torch.Tensor], int]:
    ids = (root / "index.txt").read_text(encoding="utf-8").splitlines()
    ids = [i.strip() for i in ids]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate entity IDs in index.txt")
    if (root / "embs.npy").exists():
        arr = np.load(root / "embs.npy", allow_pickle=False)
    elif (root / "embs.pkl").exists() and trust_pickle:
        # Only do this for a trusted locally downloaded benchmark artifact.
        with (root / "embs.pkl").open("rb") as f:
            arr = np.asarray(pickle.load(f), dtype=np.float32)
    else:
        raise ValueError("Provide embs.npy or use --trust-pickle for trusted upstream embs.pkl")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or not arr.shape[1] or arr.shape[0] != len(ids) or not np.isfinite(arr).all():
        raise ValueError("Invalid entity feature matrix")
    data = {v: torch.from_numpy(row.copy()) for v, row in zip(ids, arr) if v in entities}
    absent = entities - data.keys()
    if absent and missing == "error":
        raise ValueError(f"{len(absent)} missing features; first IDs: {sorted(absent)[:5]}")
    if absent and missing != "zero":
        raise ValueError("Invalid missing feature policy")
    for v in absent:
        data[v] = torch.zeros(arr.shape[1], dtype=torch.float32)
    return data, arr.shape[1]

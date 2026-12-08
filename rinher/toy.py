"""Generate a clearly synthetic, fully-inductive regression fixture."""
from pathlib import Path
import numpy as np


def write_toy(root: Path):
    d = root / "TOY"
    d.mkdir(parents=True, exist_ok=True)
    # Independent entity IDs, shared role vocabulary. Inference queries use
    # facts with main triples absent from the observed inference graph.
    rows = {
        "train": ["tr_a,visits,tr_b,season,tr_s,", "tr_b,visits,tr_c,season,tr_t,",
                  "tr_c,visits,tr_a,season,tr_s,", "tr_d,visits,tr_c,season,tr_t,"],
        "inference": ["te_a,visits,te_b,season,te_s,", "te_b,visits,te_c,season,te_t,",
                      "te_c,visits,te_d,season,te_s,", "te_d,visits,te_a,season,te_t,"],
        "valid": ["te_a,visits,te_c,season,te_s,"],
        "test": ["te_b,visits,te_d,season,te_t,"]}
    for part, lines in rows.items():
        (d / f"{part}.txt").write_text("\n".join(lines) + "\n")
    ids = sorted({v for part in rows.values() for line in part
                  for v in line.split(",")[0:-1:2]})
    feats = np.random.default_rng(123).normal(size=(len(ids), 8)).astype(np.float32)
    (d / "index.txt").write_text("\n".join(ids) + "\n")
    np.save(d / "embs.npy", feats, allow_pickle=False)
    return d

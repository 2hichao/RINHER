"""Training and evaluation of transfer induction and local completion."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import random
import time

import numpy as np
import torch

from .data import Dataset, Query
from .sampling import SupportGraph
from .model import RINHER, ModelConfig, task_loss, consistency_loss
from .metrics import rank, ranking_metrics, average_precision
from .rationales import RationaleCache, mismatch_map


@dataclass
class TrainConfig:
    seed: int = 42
    budget: int = 16
    batch_size: int = 128
    epochs: int = 300
    negatives: int = 50
    lr: float = 1e-4
    weight_decay: float = 0.01
    consistency_weight: float = 0.3
    rationale_mode: str = "clean"
    patience: int = 30
    prediction: str = "both"
    max_queries: int = 0
    lsc_eval_negatives: str = "1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def query_seed(seed: int, q: Query, suffix: str = "") -> int:
    digest = hashlib.sha256(f"{seed}:{q.key}:{suffix}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def limit_queries(queries: list[Query], maximum: int, seed: int) -> list[Query]:
    if maximum and len(queries) > maximum:
        return random.Random(seed).sample(queries, maximum)
    return list(queries)


class Pipeline:
    def __init__(self, dataset: Dataset, model: RINHER, train: TrainConfig,
                 cache: RationaleCache | None, features=None):
        self.ds, self.model, self.cfg = dataset, model, train
        self.cache, self.features = cache, features
        self.graphs = {p: SupportGraph(dataset.facts[p]) for p in ("train", "inference")}
        self.pools = {p: sorted(dataset.pool(p)) for p in ("train", "test")}
        self.train_truths = dataset.truths("train")
        self.eval_truths = dataset.truths("test", evaluation=True)
        if min(train.budget, train.negatives, train.batch_size, train.epochs) < 1:
            raise ValueError("Training and sampling sizes must be positive")
        if train.lsc_eval_negatives != "all" and int(train.lsc_eval_negatives) < 1:
            raise ValueError("LSC evaluation negatives must be positive or all")
        if train.consistency_weight < 0 or train.lr <= 0:
            raise ValueError("Invalid loss weight or learning rate")
        if train.rationale_mode not in ("clean", "random", "mismatch"):
            raise ValueError("Invalid rationale mode")
        if model.config.fusion != "none" and cache is None:
            raise ValueError("Semantics enabled; supply a prepared --cache")
        if model.config.fusion == "none" and train.consistency_weight != 0:
            raise ValueError("No-rationale model must have consistency weight 0")
        self.mismatches = {}
        self.query_lists = {p: dataset.queries(p, train.prediction) for p in ("train", "valid", "test")}
        if cache and train.rationale_mode == "mismatch":
            for p, qs in self.query_lists.items():
                self.mismatches[p] = mismatch_map(qs, train.seed)

    def vector(self, query: Query, split: str):
        if self.model.config.fusion == "none":
            return None
        return self.cache.vector(query, self.cfg.rationale_mode, self.cfg.seed,
                                 self.mismatches.get(split))

    def inputs(self, q: Query, split: str, seed: int):
        training = split == "train"
        graph = self.graphs["train" if training else "inference"]
        known = (self.train_truths if training else self.eval_truths).get(q.key, set())
        rng = random.Random(query_seed(seed, q, "sample"))
        c = self.model.config
        if c.task == "LSC":
            count = 1 if training else (None if self.cfg.lsc_eval_negatives == "all"
                                        else int(self.cfg.lsc_eval_negatives))
            negatives = graph.local_negatives(q, known, c.hops, self.cfg.budget, rng, count)
            if not negatives:
                return None
            # Each candidate is separately used as a sampling seed. The gold
            # completion never enters the message-passing graph as a fact.
            samples = [graph.build(q, [v], c.hops, self.cfg.budget,
                       random.Random(query_seed(seed, q, f"local:{v}")),
                       local_candidate=v) for v in [q.target] + negatives]
            return samples, [1.] + [0.] * len(negatives)
        pool = self.pools["train" if training else "test"]
        if training:
            candidates = graph.transfer_candidates(q, pool, known, self.cfg.negatives, rng)
        else:
            candidates = [q.target] + [v for v in pool if v != q.target and v not in known]
        sample = graph.build(q, candidates, c.hops, self.cfg.budget, rng)
        return [sample], [1.] + [0.] * (len(candidates)-1)

    def predict(self, q: Query, split: str, seed: int):
        inp = self.inputs(q, split, seed)
        if inp is None:
            return None
        samples, labels = inp
        z = self.vector(q, split)
        outputs = [self.model(s, z, self.features) for s in samples]
        logits = torch.cat([p.logits for p in outputs])
        y = logits.new_tensor(labels)
        return logits, y, outputs

    @torch.no_grad()
    def evaluate(self, split: str, out_path: Path | None = None):
        self.model.eval()
        qs = limit_queries(self.query_lists[split], self.cfg.max_queries,
                           self.cfg.seed)
        groups = {k: [] for k in ("primary", "qualifier", "all")}
        skipped = 0
        started = time.perf_counter()
        records = []
        for q in qs:
            result = self.predict(q, split, self.cfg.seed)
            if result is None:
                skipped += 1
                continue
            logits, labels, _ = result
            scores = logits.cpu().numpy()
            if not np.isfinite(scores).all():
                raise RuntimeError("Non-finite prediction scores")
            if self.model.config.task == "LSC":
                value = (labels.cpu().tolist(), scores.tolist())
                row = {"key": q.key, "target": q.target, "kind": q.kind,
                       "labels": value[0], "scores": value[1]}
            else:
                value = rank(scores, 0)
                row = {"key": q.key, "target": q.target, "kind": q.kind,
                       "rank": value, "candidate_count": len(scores)}
            groups[q.kind].append(value)
            groups["all"].append(value)
            records.append(row)
        stats = {}
        for kind, values in groups.items():
            if self.model.config.task == "LSC":
                ys = [v for pair in values for v in pair[0]]
                ss = [v for pair in values for v in pair[1]]
                stats[kind] = {"count": len(values)}
                if values:
                    stats[kind]["AUC-PR"] = average_precision(ys, ss)
            else:
                stats[kind] = ranking_metrics(values)
        stats.update({"split": split, "skipped": skipped, "requested": len(qs),
                      "seconds": time.perf_counter() - started})
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as f:
                for row in records:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return stats

    def train_epoch(self, optimizer, epoch: int) -> dict:
        self.model.train()
        seed = self.cfg.seed + epoch
        rng = random.Random(seed)
        qs = limit_queries(self.query_lists["train"], self.cfg.max_queries, self.cfg.seed)
        rng.shuffle(qs)
        if not qs:
            raise ValueError("No training queries for selected prediction type")
        loss_sum, processed, skipped = 0., 0, 0
        weight = self.cfg.consistency_weight
        method = self.model.config.consistency
        for start in range(0, len(qs), self.cfg.batch_size):
            batch = qs[start:start+self.cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            actual = 0
            hs, zs, pending = [], [], []
            for q in batch:
                result = self.predict(q, "train", seed)
                if result is None:
                    skipped += 1
                    continue
                logits, labels, outputs = result
                loss = task_loss(logits, labels)
                if weight:
                    if method == "infonce":
                        pending.append(loss)
                        hs.append(outputs[0].query_embedding)
                        zs.append(outputs[0].semantic_embedding)
                    else:
                        h = torch.stack([p.query_embedding for p in outputs])
                        z = torch.stack([p.semantic_embedding for p in outputs])
                        loss = loss + weight * consistency_loss(h, z, method)
                if not (weight and method == "infonce"):
                    loss.backward()
                loss_sum += float(loss.detach())
                actual += 1
            if actual:
                if weight and method == "infonce":
                    base = torch.stack(pending).mean()
                    if actual >= 2:
                        base = base + weight * consistency_loss(torch.stack(hs), torch.stack(zs), method)
                    base.backward()
                else:
                    for param in self.model.parameters():
                        if param.grad is not None:
                            param.grad.div_(actual)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                processed += actual
        if not processed:
            raise RuntimeError("No usable training queries; check graph and candidate settings")
        return {"loss": loss_sum / processed, "processed": processed, "skipped": skipped}

    def checkpoint(self, directory: Path, epoch: int, stats: dict):
        path = directory / "best.pt"
        tmp = directory / "best.tmp.pt"
        torch.save({"weights": self.model.state_dict(), "roles": self.model.roles,
                    "model_config": asdict(self.model.config), "train_config": asdict(self.cfg),
                    "dataset": {"name": self.ds.name, "version": self.ds.version,
                                "fingerprint": self.ds.fingerprint()},
                    "cache_fingerprint": self.cache.fingerprint if self.cache else None,
                    "epoch": epoch, "validation": stats}, tmp)
        tmp.replace(path)
        return path

    def fit(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "best.pt").exists() or (directory / "history.jsonl").exists():
            raise FileExistsError("Run directory already contains a training run")
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr,
                                      weight_decay=self.cfg.weight_decay)
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                              factor=0.5, patience=5)
        metric = "AUC-PR" if self.model.config.task == "LSC" else "MRR"
        best, stale = -float("inf"), 0
        for epoch in range(1, self.cfg.epochs + 1):
            train = self.train_epoch(optimizer, epoch)
            valid = self.evaluate("valid")
            if metric not in valid["all"]:
                raise RuntimeError("No usable validation queries")
            value = valid["all"][metric]
            schedule.step(value)
            row = {"epoch": epoch, "train": train, "validation": valid,
                   "lr": optimizer.param_groups[0]["lr"]}
            print(json.dumps(row), flush=True)
            with (directory / "history.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if value > best:
                best, stale = value, 0
                self.checkpoint(directory, epoch, valid)
            else:
                stale += 1
                if self.cfg.patience and stale >= self.cfg.patience:
                    break
        best_state = torch.load(directory / "best.pt", map_location=self.model.device,
                                weights_only=True)
        self.model.load_state_dict(best_state["weights"])
        return best_state["epoch"]

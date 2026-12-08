"""N-ary facts, upstream benchmark adapter, masked queries and filtered truths.

An entity is a string, a role is a typed relation string; neither is a learned
entity ID. Facts preserve multiplicity. Only complete observed support facts
are used for message passing.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

Pair = tuple[str, str]
Fact = tuple[Pair, ...]
PARTS = ("train", "inference", "valid", "test")


def canonical(pairs: Iterable[Pair]) -> Fact:
    return tuple(sorted(pairs))


def key_of(observed: Fact, target_role: str) -> str:
    return json.dumps([canonical(observed), target_role], ensure_ascii=False,
                      separators=(",", ":"))


@dataclass(frozen=True)
class Query:
    observed: Fact
    target_role: str
    target: str
    fact: Fact
    kind: str

    @property
    def key(self) -> str:
        return key_of(self.observed, self.target_role)


def mask_fact(fact: Fact, kind: str = "both") -> list[Query]:
    if kind not in ("both", "primary", "qualifier"):
        raise ValueError("kind must be both, primary or qualifier")
    fact = canonical(fact)
    out = []
    for i, (role, value) in enumerate(fact):
        group = "qualifier" if role.startswith("qualifier:") else "primary"
        if kind in ("both", group):
            out.append(Query(fact[:i] + fact[i+1:], role, value, fact, group))
    return list(dict.fromkeys(out))


def read_statements(path: Path, max_arity: int = 7) -> list[Fact]:
    """NS-HART format: head,relation,tail[,qualifier-role,qualifier-value]*[,].
    Both files with and without the terminal comma are supported. Reject
    malformed records rather than silently interpreting incorrect positions.
    """
    out = []
    with path.open(encoding="utf-8", newline="") as f:
        for line_no, row in enumerate(csv.reader(f), 1):
            if not row or all(not x.strip() for x in row):
                continue
            row = [x.strip() for x in row]
            if row[-1] == "":
                row.pop()
            if len(row) < 3 or len(row) % 2 != 1 or any(not x for x in row):
                raise ValueError(f"{path}:{line_no}: invalid n-ary statement")
            h, r, t, *qual = row
            p = [(f"head:{r}", h), (f"tail:{r}", t)]
            p.extend((f"qualifier:{qual[i]}", qual[i+1])
                     for i in range(0, len(qual), 2))
            # Match upstream arity cap: retain primary and first qualifiers.
            out.append(canonical(p[:max_arity]))
    return out


def entities(facts: Iterable[Fact]) -> set[str]:
    return {e for fact in facts for _, e in fact}


def main_triple(fact: Fact) -> Fact:
    return tuple(pair for pair in fact if pair[0].startswith(("head:", "tail:")))


@dataclass
class Dataset:
    facts: dict[str, list[Fact]]
    root: Path
    name: str
    version: str

    @classmethod
    def load(cls, root: str | Path, name: str, version: str = "v1",
             max_arity: int = 7, strict: bool = True) -> Dataset:
        if max_arity < 2:
            raise ValueError("max_arity must be >= 2")
        if any(Path(s).name != s for s in (name, version)):
            raise ValueError("dataset and version must be directory names")
        root = Path(root) / name
        if (root / "statements").is_dir():
            base = root / "statements" / version
            names = {"train": "transductive_train", "inference": "inductive_train",
                     "valid": "inductive_val", "test": "inductive_ts"}
        else:
            base = root
            names = dict(zip(PARTS, PARTS))
        facts = {p: read_statements(base / f"{names[p]}.txt", max_arity)
                 for p in PARTS}
        ds = cls(facts, root, name, version)
        ds.validate(strict)
        return ds

    def validate(self, strict: bool = True) -> None:
        if any(not self.facts[p] for p in PARTS):
            raise ValueError("All four partitions must contain at least one fact")
        train, inference = self.pool("train"), self.pool("test")
        overlap = train & inference
        if overlap:
            raise ValueError(f"Training and inference share {len(overlap)} entity IDs")
        roles = {r for f in self.facts["train"] for r, _ in f}
        unseen = {r for p in PARTS[1:] for f in self.facts[p] for r, _ in f} - roles
        if unseen:
            raise ValueError(f"Unseen inference roles: {sorted(unseen)[:10]}")
        if strict:
            seen = set()
            for p in PARTS:
                current = {main_triple(f) for f in self.facts[p]}
                if seen & current:
                    raise ValueError(f"Primary-triple overlap across splits: {p}")
                seen.update(current)

    def pool(self, split: str) -> set[str]:
        if split == "train":
            return entities(self.facts["train"])
        return entities(f for p in PARTS[1:] for f in self.facts[p])

    @property
    def roles(self) -> list[str]:
        return sorted({r for f in self.facts["train"] for r, _ in f})

    def queries(self, split: str, kind: str = "both") -> list[Query]:
        return list(dict.fromkeys(q for f in self.facts[split] for q in mask_fact(f, kind)))

    def truths(self, split: str, *, evaluation: bool = False) -> dict[str, set[str]]:
        # During training, never consult validation/test targets. During
        # evaluation, all known inference truths are used only for filtering.
        parts = ("train",) if split == "train" else (
            ("inference", "valid", "test") if evaluation else ("inference",))
        out = defaultdict(set)
        for p in parts:
            for q in self.queries(p):
                out[q.key].add(q.target)
        return dict(out)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for p in PARTS:
            h.update(json.dumps([p, sorted(self.facts[p])],
                                ensure_ascii=False).encode())
        return h.hexdigest()


def read_labels(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    labels = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            fields = line.rstrip("\n").split("\t", 1)
            if len(fields) == 2:
                labels[fields[0]] = fields[1]
    return labels

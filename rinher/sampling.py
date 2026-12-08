"""Bounded query-specific incidence sampling (Sec. 4.1, Appendix A)."""
from __future__ import annotations
import math
import random
from collections import defaultdict, Counter, deque
from dataclasses import dataclass
from .data import Fact, Query


@dataclass
class Sample:
    query: Query
    edges: list[tuple[tuple[str, str | None], ...]]
    nodes: list[str]
    candidates: list[str]
    initial_roles: list[list[tuple[str, int]]]
    distances: list[int]
    candidate_roles: list[list[tuple[str, int]]]


class SupportGraph:
    def __init__(self, facts: list[Fact]):
        self.facts = list(dict.fromkeys(facts))
        self.incidence = defaultdict(list)
        self.fact_index = {f: i for i, f in enumerate(self.facts)}
        self.role_counts = defaultdict(Counter)
        for i, fact in enumerate(self.facts):
            for v in sorted({v for _, v in fact}):
                self.incidence[v].append(i)
            for r, v in fact:
                self.role_counts[v][r] += 1

    def excluded(self, query: Query) -> set[int]:
        # Always exclude the precise completed source fact if in support.
        return {self.fact_index[query.fact]} if query.fact in self.fact_index else set()

    def sample_ids(self, starts: list[str], query: Query, hops: int, budget: int,
                   rng: random.Random) -> set[int]:
        exclude = self.excluded(query)
        frontier, visited, selected = set(starts), set(), set()
        for hop in range(1, hops + 1):
            cap = budget if hop == 1 else max(1, int(math.log(budget, hop)))
            next_frontier = set()
            for v in sorted(frontier - visited):
                available = [i for i in self.incidence.get(v, []) if i not in exclude]
                picked = rng.sample(available, min(cap, len(available)))
                for i in picked:
                    selected.add(i)
                    next_frontier.update(e for _, e in self.facts[i])
            visited.update(frontier)
            frontier = next_frontier - visited
        return selected

    def roles_for(self, values: list[str], query: Query) -> list[list[tuple[str, int]]]:
        removed = defaultdict(Counter)
        for i in self.excluded(query):
            for r, v in self.facts[i]:
                removed[v][r] += 1
        return [sorted((self.role_counts.get(v, Counter()) - removed.get(v, Counter())).items()) for v in values]

    def build(self, query: Query, candidates: list[str], hops: int, budget: int,
              rng: random.Random, *, local_candidate: str | None = None) -> Sample:
        if hops < 1 or budget < 1:
            raise ValueError("hops and budget must be positive")
        observed = [v for _, v in query.observed]
        starts = observed + ([local_candidate] if local_candidate is not None else [])
        ids = self.sample_ids(starts, query, hops, budget, rng)
        # None is the masked virtual entity; no gold target is inserted here.
        edges = [query.observed + ((query.target_role, None),)]
        edges += [self.facts[i] for i in sorted(ids)]
        nodes = sorted({v for f in edges for _, v in f if v is not None}
                       | ({local_candidate} if local_candidate is not None else set()))
        adj = defaultdict(list)
        for i, f in enumerate(edges[1:], 1):
            for v in {v for _, v in f}:
                adj[v].append(i)
        dist = {v: 1 for v in observed}
        queue = deque(sorted(dist))
        seen_edges = set()
        while queue:
            v = queue.popleft()
            for i in adj[v]:
                if i in seen_edges:
                    continue
                seen_edges.add(i)
                for _, u in edges[i]:
                    if u not in dist:
                        dist[u] = dist[v] + 1
                        queue.append(u)
        return Sample(query, edges, nodes, list(candidates), self.roles_for(nodes, query),
                      [min(dist.get(v, hops + 2), hops + 2) for v in nodes],
                      self.roles_for(candidates, query))

    def transfer_candidates(self, query: Query, pool: list[str], known: set[str],
                            n: int, rng: random.Random) -> list[str]:
        blocked = set(known) | {query.target}
        selected = []
        # Rejection sampling is uniform without replacement and avoids scanning
        # a large vocabulary for every training query. Bound retries.
        if len(pool) > 4 * (n + len(blocked)):
            seen = set(blocked)
            for _ in range(8 * n):
                v = rng.choice(pool)
                if v not in seen:
                    selected.append(v)
                    seen.add(v)
                    if len(selected) == n:
                        return [query.target] + selected
        negatives = [v for v in pool if v not in blocked and v not in selected]
        selected.extend(rng.sample(negatives, min(n-len(selected), len(negatives))))
        if not selected:
            raise ValueError("No valid negative candidates")
        return [query.target] + selected

    def local_negatives(self, query: Query, known: set[str], hops: int, budget: int,
                        rng: random.Random, count: int | None = 1) -> list[str]:
        starts = [v for _, v in query.observed] + [query.target]
        ids = self.sample_ids(starts, query, hops, budget, rng)
        pool = sorted(({v for i in ids for _, v in self.facts[i]} | set(starts))
                      - known - {query.target})
        return pool if count is None else rng.sample(pool, min(count, len(pool)))

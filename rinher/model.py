"""Shared sequence Transformer with query-conditioned V→E and E→V updates."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Mapping
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .sampling import Sample


@dataclass
class ModelConfig:
    task: str = "SOTI"
    dim: int = 200
    heads: int = 4
    hidden: int = 512
    layers: int = 2
    hops: int = 2
    max_arity: int = 7
    max_degree: int = 32
    dropout: float = 0.2
    rationale_dim: int = 384
    feature_dim: int = 0
    fusion: str = "token"  # token, none, input, final, late
    positions: str = "full"  # full, simple, same
    late_alpha: float = 1.0
    consistency: str = "cosine"

    def __post_init__(self):
        self.task = self.task.upper()
        if self.task not in ("FATI", "SOTI", "LSC"):
            raise ValueError("Invalid task")
        if self.dim < 1 or self.heads < 1 or self.dim % self.heads:
            raise ValueError("dim must be a positive multiple of heads")
        if min(self.layers, self.hops, self.max_degree, self.rationale_dim,
               self.hidden) < 1 or self.max_arity < 2:
            raise ValueError("Invalid model dimensions")
        if self.task == "FATI" and self.feature_dim < 1:
            raise ValueError("FATI requires entity feature vectors")
        if self.fusion not in ("token", "none", "input", "final", "late"):
            raise ValueError("Invalid fusion method")
        if self.positions not in ("full", "simple", "same"):
            raise ValueError("Invalid positional encoding")
        if self.consistency not in ("cosine", "mse", "infonce"):
            raise ValueError("Invalid consistency objective")


@dataclass
class Prediction:
    logits: Tensor
    query_embedding: Tensor
    semantic_embedding: Tensor | None


class RINHER(nn.Module):
    def __init__(self, roles: list[str], config: ModelConfig):
        super().__init__()
        self.config = config
        self.roles = roles
        self.role_to_id = {r: i for i, r in enumerate(roles)}
        c = config
        self.role = nn.Embedding(len(roles), c.dim)
        self.distance = nn.Embedding(c.hops + 3, c.dim) if c.task == "LSC" else None
        self.feature_projection = nn.Linear(c.feature_dim, c.dim, bias=False) if c.task == "FATI" else None
        self.semantic_projection = nn.Linear(c.rationale_dim, c.dim, bias=False) if c.fusion != "none" else None
        self.position = nn.Embedding(2*c.max_arity + 4, c.dim)
        self.cls_edge = nn.Parameter(torch.empty(c.dim))
        self.cls_node = nn.Parameter(torch.empty(c.dim))
        self.mask_entity = nn.Parameter(torch.empty(c.dim))
        layer = nn.TransformerEncoderLayer(c.dim, c.heads, c.hidden, c.dropout,
                                           batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, c.layers, enable_nested_tensor=False)
        self.fusion_projection = (nn.Linear(2*c.dim, c.dim)
                                  if c.fusion in ("input", "final") else None)
        self.semantic_score = nn.Linear(c.dim, c.dim, bias=False) if c.fusion == "late" else None
        nn.init.xavier_uniform_(self.role.weight)
        for proj in (self.feature_projection, self.semantic_projection,
                     self.fusion_projection, self.semantic_score):
            if proj is not None:
                nn.init.xavier_uniform_(proj.weight)
        for p in (self.cls_edge, self.cls_node, self.mask_entity):
            nn.init.normal_(p, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)

    @property
    def device(self):
        return self.role.weight.device

    def initial(self, values: list[str], role_lists: list[list[tuple[str, int]]],
                distances: list[int] | None, features: Mapping[str, Tensor] | None) -> Tensor:
        c = self.config
        if not values:
            return self.role.weight.new_empty((0, c.dim))
        if c.task == "FATI":
            if features is None:
                raise ValueError("Missing FATI features")
            return self.feature_projection(torch.stack([features[v] for v in values]).to(self.device))
        if c.task == "LSC":
            if distances is None:
                raise ValueError("LSC distance initialization requires local distances")
            return self.distance(torch.tensor(distances, device=self.device))
        # Shared role embeddings, weighted by incidence multiplicity.
        ids, row_ids, weights = [], [], []
        for i, roles in enumerate(role_lists):
            for r, n in roles:
                ids.append(self.role_to_id[r])
                row_ids.append(i)
                weights.append(n)
        result = self.role.weight.new_zeros((len(values), c.dim))
        if ids:
            index = torch.tensor(row_ids, device=self.device)
            counts = torch.tensor(weights, device=self.device, dtype=result.dtype)
            vectors = self.role(torch.tensor(ids, device=self.device)) * counts[:, None]
            result = result.index_add(0, index, vectors)
            denom = result.new_zeros(len(values)).index_add(0, index, counts)
            result = result / denom.clamp_min(1)[:, None]
        return result

    def _encode(self, sequence: list[Tensor]) -> Tensor:
        lengths = torch.tensor([len(s) for s in sequence], device=self.device)
        x = pad_sequence(sequence, batch_first=True)
        padding = torch.arange(x.shape[1], device=self.device)[None, :] >= lengths[:, None]
        return self.encoder(x, src_key_padding_mask=padding)[:, 0]

    def _pair_positions(self, i: int, n: int, masked: bool) -> tuple[int, int]:
        c = self.config
        if c.positions == "same":
            return 0, 0
        if c.positions == "simple":
            return 1, 0
        # role position i+n, entity position i, with a unique masked-role slot.
        return (2*c.max_arity if masked else i+n), i

    def forward(self, sample: Sample, rationale: Tensor | None = None,
                features: Mapping[str, Tensor] | None = None) -> Prediction:
        c = self.config
        node_id = {v: i for i, v in enumerate(sample.nodes)}
        x0 = self.initial(sample.nodes, sample.initial_roles, sample.distances, features)
        x = x0
        z = None
        if self.semantic_projection is not None:
            if rationale is None or rationale.shape != (c.rationale_dim,):
                raise ValueError(f"Expected one frozen rationale vector of dimension {c.rationale_dim}")
            z = self.semantic_projection(rationale.to(self.device).detach())

        # Build ordered, repeated role-entity incidences. Pair order is canonical
        # (independent of input order), not an entity-ID embedding.
        edges = [sorted(e, key=lambda p: (p[0], p[1] is None, p[1] or ""))
                 for e in sample.edges]
        node_inc = [[] for _ in sample.nodes]
        for eid, pairs in enumerate(edges):
            if len(pairs) > c.max_arity:
                raise ValueError("Fact exceeds max_arity")
            for v in set(v for _, v in pairs if v is not None):
                node_inc[node_id[v]].append(eid)
        cls_pos = 0 if c.positions == "same" else 2*c.max_arity+1
        sem_pos = 0 if c.positions == "same" else 2*c.max_arity+2
        h = None
        for k in range(c.hops):
            seqs = []
            for eid, pairs in enumerate(edges):
                cls = self.cls_edge
                if z is not None and c.fusion == "input" and eid == 0 and k == 0:
                    cls = self.fusion_projection(torch.cat([cls, z]))
                tokens = [cls + self.position.weight[cls_pos]]
                if z is not None and c.fusion == "token":
                    # Same query semantic context for every edge of this subgraph.
                    tokens.append(z + self.position.weight[sem_pos])
                n = len(pairs)
                for i, (r, v) in enumerate(pairs):
                    rp, vp = self._pair_positions(i, n, v is None)
                    tokens.append(self.role.weight[self.role_to_id[r]] + self.position.weight[rp])
                    tokens.append((self.mask_entity if v is None else x[node_id[v]])
                                  + self.position.weight[vp])
                seqs.append(torch.stack(tokens))
            h = self._encode(seqs)

            # E→V aggregation, no ordering-dependent positional encoding.
            if sample.nodes:
                seqs = []
                for inc in node_inc:
                    ids = inc[:c.max_degree]  # query edge appears first
                    seqs.append(torch.cat([self.cls_node[None], h[ids]], dim=0))
                updated = self._encode(seqs)
                has_inc = torch.tensor([bool(inc) for inc in node_inc], device=self.device)
                x = torch.where(has_inc[:, None], updated, x0)
        q = h[0]
        if c.fusion == "final" and z is not None:
            q = self.fusion_projection(torch.cat([q, z]))

        # Initial-embedding fallback for candidates not reached by sampling.
        missing = [v for v in sample.candidates if v not in node_id]
        missing_roles = [roles for v, roles in zip(sample.candidates, sample.candidate_roles)
                         if v not in node_id]
        ext = self.initial(missing, missing_roles, None, features)
        all_x = torch.cat([x, ext], dim=0)
        ext_index = {v: i + len(x) for i, v in enumerate(missing)}
        idx = [node_id[v] if v in node_id else ext_index[v] for v in sample.candidates]
        cand = all_x[torch.tensor(idx, device=self.device)]
        logits = cand @ q
        if c.fusion == "late" and z is not None:
            logits = logits + c.late_alpha * (cand @ self.semantic_score(z))
        return Prediction(logits, q, z)


def consistency_loss(h: Tensor, z: Tensor, method: str = "cosine",
                     temperature: float = 0.1) -> Tensor:
    if method == "cosine":
        return (1 - F.cosine_similarity(h, z, dim=-1)).mean()
    if method == "mse":
        return F.mse_loss(h, z)
    if method == "infonce":
        if h.ndim != 2 or h.shape[0] < 2:
            raise ValueError("InfoNCE needs at least two query representations")
        logits = F.normalize(h, dim=-1) @ F.normalize(z, dim=-1).T / temperature
        labels = torch.arange(h.shape[0], device=h.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    raise ValueError(method)


def task_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Stable negative binary log-likelihood, Eq. 18 (minimization)."""
    return F.binary_cross_entropy_with_logits(logits, labels)

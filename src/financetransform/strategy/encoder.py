"""策略神经编码器：把形式化策略 AST 编码为 Looped Transformer 可交叉注意力查询的记忆矩阵。

输入（由 :func:`~financetransform.strategy.ast_ir.encode_strategy` 产生并经 :func:`collate_encodings` 补齐）：

- ``token_ids``        (B, M)  词表编号
- ``node_depths``      (B, M)  树深度
- ``sibling_indices``  (B, M)  兄弟序号
- ``role_tags``        (B, M)  子句角色（alpha / pre / hard / soft / hint / sizing）
- ``node_types``       (B, M)  句法类别（可选）
- ``dim_ids``          (B, M)  量纲编号（可选）
- ``values``           (B, M)  数值通道（常量 / 参数默认值，可选）
- ``parent_indices``   (B, M)  父节点位置（可选，用于父子嵌入融合）
- ``constraint_features`` (B, C) 硬约束数值向量（Z3 推导的限额 + 结构统计）

输出 :class:`StrategyEncoderOutput`：

- ``strategy_mem``              (B, M, D_s)
- ``strategy_global``           (B, D_s)
- ``strategy_key_padding_mask`` (B, M)  True 表示 padding（与 ``nn.MultiheadAttention`` 约定一致）

``D_s`` 需等于 ``LoopedTransformerConfig.strategy_token_dim``，即可直接作为
:class:`~financetransform.models.looped_transformer.StrategyLoopedTransformer` 的
``strategy_mem / strategy_global / strategy_key_padding_mask`` 输入。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np
import torch
import torch.nn as nn

from financetransform.strategy.ast_ir import (
    DEFAULT_VOCAB,
    DIM_IDS,
    NodeType,
    Role,
    StrategyEncoding,
    StrategySpec,
    encode_strategy,
)
from financetransform.strategy.verifier import HardLimits, derive_hard_limits, verify_causality

#: 约束特征维度：9 个限额 + 7 个结构统计
CONSTRAINT_FEATURE_DIM = 16
_ENCODING_FIELDS = (
    "token_ids",
    "node_depths",
    "sibling_indices",
    "role_tags",
    "node_types",
    "dim_ids",
    "values",
    "parent_indices",
)


def constraint_feature_vector(spec: StrategySpec, limits: HardLimits | None = None) -> np.ndarray:
    """构造策略约束嵌入的数值输入 ``(CONSTRAINT_FEATURE_DIM,)``。

    前 9 维为 :class:`HardLimits`（Z3 推导），后 7 维为结构统计（子句数量、alpha 深度/规模、
    预热长度的对数等），全部缩放到 O(1) 量级。
    """
    lim = limits or derive_hard_limits(spec)
    proof = verify_causality(spec)
    vec = list(lim.as_vector())
    vec += [
        len(spec.hard_invariants) / 8.0,
        len(spec.soft_invariants) / 8.0,
        len(spec.preconditions) / 8.0,
        len(spec.parameters) / 16.0,
        spec.alpha.depth() / 16.0,
        spec.alpha.size() / 64.0,
        math.log1p(proof.warmup) / 6.0,
    ]
    out = np.asarray(vec, dtype=np.float32)
    assert out.shape == (CONSTRAINT_FEATURE_DIM,)
    return out


def collate_encodings(
    encodings: Sequence[StrategyEncoding],
    *,
    max_len: int | None = None,
    pad_id: int | None = None,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """把多条变长编码补齐为批张量，并生成 ``key_padding_mask``（True = padding）。"""
    if not encodings:
        raise ValueError("encodings 不能为空")
    pad = DEFAULT_VOCAB.pad_id if pad_id is None else pad_id
    length = max(len(e) for e in encodings)
    if max_len is not None:
        length = min(length, max_len)
    bsz = len(encodings)
    batch: dict[str, torch.Tensor] = {}
    for name in _ENCODING_FIELDS:
        is_float = name == "values"
        fill = 0.0 if is_float else (pad if name == "token_ids" else (-1 if name == "parent_indices" else 0))
        arr = np.full((bsz, length), fill, dtype=np.float32 if is_float else np.int64)
        for i, enc in enumerate(encodings):
            seq = getattr(enc, name)[:length]
            arr[i, : len(seq)] = seq
        batch[name] = torch.as_tensor(arr, device=device)
    mask = np.ones((bsz, length), dtype=bool)
    for i, enc in enumerate(encodings):
        mask[i, : min(len(enc), length)] = False
    batch["key_padding_mask"] = torch.as_tensor(mask, device=device)
    return batch


@dataclass(frozen=True, slots=True)
class StrategyEncoderConfig:
    """策略编码器超参数（默认 ``d_model=128`` 与 ``LoopedTransformerConfig.strategy_token_dim`` 对齐）。"""

    vocab_size: int = DEFAULT_VOCAB.size
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    ffn_mult: int = 4
    max_len: int = 256
    max_depth: int = 32
    max_siblings: int = 16
    num_roles: int = len(Role)
    num_node_types: int = len(NodeType)
    num_dims: int = len(DIM_IDS)
    constraint_dim: int = CONSTRAINT_FEATURE_DIM
    dropout: float = 0.1


class StrategyEncoderOutput(NamedTuple):
    strategy_mem: torch.Tensor
    strategy_global: torch.Tensor
    strategy_key_padding_mask: torch.Tensor
    strategy_role_tags: torch.Tensor


class StrategyEncoder(nn.Module):
    """树结构感知的策略 Transformer 编码器。

    结构：

    1. 记号嵌入 = token + 深度 + 兄弟序号 + 角色 + 句法类别 + 量纲 + 绝对位置 + 数值通道投影；
    2. 父子融合：每个节点再加上其父节点记号嵌入的线性投影（显式注入树边信息）；
    3. 约束嵌入经 FiLM（零初始化）调制全部记号，使硬约束数值直接影响记忆表征；
    4. Pre-LN Transformer Encoder（带 ``src_key_padding_mask``）；
    5. 全局向量 = MLP([CLS 输出, 掩码均值池化, 约束嵌入])。
    """

    def __init__(self, config: StrategyEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or StrategyEncoderConfig()
        cfg = self.config
        d = cfg.d_model
        self.token_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=DEFAULT_VOCAB.pad_id)
        self.depth_emb = nn.Embedding(cfg.max_depth, d)
        self.sibling_emb = nn.Embedding(cfg.max_siblings, d)
        self.role_emb = nn.Embedding(cfg.num_roles, d)
        self.type_emb = nn.Embedding(cfg.num_node_types, d)
        self.dim_emb = nn.Embedding(cfg.num_dims, d)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.max_len, d) * 0.02)
        self.value_proj = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.parent_proj = nn.Linear(d, d, bias=False)
        self.emb_norm = nn.LayerNorm(d)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.constraint_mlp = nn.Sequential(
            nn.Linear(cfg.constraint_dim, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d)
        )
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.num_heads,
            dim_feedforward=d * cfg.ffn_mult,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.global_mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

    # ------------------------------------------------------------------
    def forward(
        self,
        token_ids: torch.Tensor,
        node_depths: torch.Tensor,
        sibling_indices: torch.Tensor,
        role_tags: torch.Tensor,
        node_types: torch.Tensor | None = None,
        dim_ids: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
        parent_indices: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        constraint_features: torch.Tensor | None = None,
    ) -> StrategyEncoderOutput:
        cfg = self.config
        bsz, length = token_ids.shape
        if length > cfg.max_len:
            raise ValueError(f"策略序列长度 {length} 超出 max_len={cfg.max_len}")
        device = token_ids.device
        if key_padding_mask is None:
            key_padding_mask = token_ids == DEFAULT_VOCAB.pad_id
        key_padding_mask = key_padding_mask.to(torch.bool)
        if bool(key_padding_mask.all(dim=1).any()):
            raise ValueError("存在完全为 padding 的策略序列")
        zeros = torch.zeros_like(token_ids)

        tok = self.token_emb(token_ids)
        h = (
            tok
            + self.depth_emb(node_depths.clamp(0, cfg.max_depth - 1))
            + self.sibling_emb(sibling_indices.clamp(0, cfg.max_siblings - 1))
            + self.role_emb(role_tags.clamp(0, cfg.num_roles - 1))
            + self.type_emb((node_types if node_types is not None else zeros).clamp(0, cfg.num_node_types - 1))
            + self.dim_emb((dim_ids if dim_ids is not None else zeros).clamp(0, cfg.num_dims - 1))
            + self.pos_emb[:, :length, :]
        )
        if values is not None:
            v = values.to(h.dtype)
            # 符号对数压缩：兼顾 1e-3 级阈值与 1e2 级窗口长度
            v_feat = torch.stack([torch.sign(v) * torch.log1p(v.abs()), (v != 0).to(h.dtype)], dim=-1)
            h = h + self.value_proj(v_feat)
        if parent_indices is not None:
            has_parent = parent_indices >= 0
            idx = parent_indices.clamp(min=0).unsqueeze(-1).expand(-1, -1, tok.shape[-1])
            parent_tok = torch.gather(tok, 1, idx) * has_parent.unsqueeze(-1).to(h.dtype)
            h = h + self.parent_proj(parent_tok)
        h = self.emb_drop(self.emb_norm(h))

        if constraint_features is None:
            constraint_features = torch.zeros(bsz, cfg.constraint_dim, device=device, dtype=h.dtype)
        c = self.constraint_mlp(constraint_features.to(h.dtype))
        gamma, beta = self.film(c).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta

        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        h = self.out_norm(h)
        valid = (~key_padding_mask).unsqueeze(-1).to(h.dtype)
        mem = h * valid

        pooled = mem.sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        cls = mem[:, 0, :]
        global_vec = self.global_mlp(torch.cat([cls, pooled, c], dim=-1))
        return StrategyEncoderOutput(mem, global_vec, key_padding_mask, role_tags)

    # ------------------------------------------------------------------
    def encode_batch(
        self,
        encodings: Sequence[StrategyEncoding],
        constraint_features: np.ndarray | torch.Tensor | None = None,
    ) -> StrategyEncoderOutput:
        """对已编码序列批量前向。"""
        device = self.pos_emb.device
        batch = collate_encodings(encodings, max_len=self.config.max_len, device=device)
        cf = None
        if constraint_features is not None:
            cf = torch.as_tensor(np.asarray(constraint_features, dtype=np.float32), device=device) if not isinstance(
                constraint_features, torch.Tensor
            ) else constraint_features.to(device)
        return self(
            token_ids=batch["token_ids"],
            node_depths=batch["node_depths"],
            sibling_indices=batch["sibling_indices"],
            role_tags=batch["role_tags"],
            node_types=batch["node_types"],
            dim_ids=batch["dim_ids"],
            values=batch["values"],
            parent_indices=batch["parent_indices"],
            key_padding_mask=batch["key_padding_mask"],
            constraint_features=cf,
        )

    def encode_specs(
        self, specs: Sequence[StrategySpec], limits: Sequence[HardLimits | None] | None = None
    ) -> StrategyEncoderOutput:
        """端到端：StrategySpec 列表 → 结构编码 + 约束向量 → 记忆矩阵。"""
        limits = list(limits) if limits is not None else [None] * len(specs)
        encs = [encode_strategy(s, max_len=self.config.max_len) for s in specs]
        cf = np.stack([constraint_feature_vector(s, lim) for s, lim in zip(specs, limits, strict=True)])
        return self.encode_batch(encs, cf)


__all__ = [
    "CONSTRAINT_FEATURE_DIM",
    "StrategyEncoder",
    "StrategyEncoderConfig",
    "StrategyEncoderOutput",
    "collate_encodings",
    "constraint_feature_vector",
]

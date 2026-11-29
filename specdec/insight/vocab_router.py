"""Block-level vocabulary routing for the DSpark draft (one routing decision per 15-token block).

The draft vocabulary is split into an always-on shared set and K groups (grouping file
written by group_lm_head.py). A router reads the frozen target's final hidden state at
the block anchor and scores each group with an independent sigmoid. A block's
shortlist is the shared set plus every group whose probability reaches the threshold;
above ``fallback`` of the vocabulary the full head is used instead. The draft (lm_head
logits + Markov W2 bias) is only allowed to propose shortlist tokens.

Training (the --route-mode of train_dspark.py):

* router: the draft is frozen, only the router learns (weighted BCE below).
* joint:  draft and router learn together. The draft's loss is a softmax restricted to
          the TRAINING shortlist = router shortlist (hard, no gradient) united with the
          oracle groups, with the target distribution renormalised on the same set, so
          the draft never learns towards a target token it was not allowed to propose.
* static: no router; the shortlist is a fixed set of the most frequent training tokens
          (the compute-matched control). Training shortlist = static set + oracle groups.
* oracle: no router; the shortlist is exactly the groups the target's tokens need
          (the upper bound of any router with this grouping). Evaluation only.

Router labels: the target's greedy token at each of the block's 15 slots (argmax of
the target logits on the draft vocabulary). Group c is positive when it holds one of
them; its weight is exp(-k/gamma) for the first slot k that needs it (as DSpark's own
position weights: an early miss voids the rest of the block). Loss per block:
  -(1/K) sum_c [ lambda * w_c * y_c * log p_c + (1 - y_c) * log(1 - p_c) ]

Reported metrics always score the INFERENCE shortlist against the UNMASKED target
distribution (eal / accept_len are what the routed draft would really get); the loss
terms come from the training shortlist. Extra metrics: route_shortlist_frac (shortlist
size / draft vocab), route_fallback (blocks on the full head), route_recall (blocks
whose shortlist holds every needed group), route_bce.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

ROUTER_FORMAT = "dspark_vocab_router_v1"
MASK_VALUE = -1.0e4  # finite: the fused losses take exp() of it; bf16-safe
MODES = ("off", "router", "joint", "static", "oracle")


@dataclass
class RouteConfig:
    mode: str
    threshold: float = 0.5
    pos_weight: float = 10.0
    gamma: float = 4.0
    fallback: float = 0.7
    router_alpha: float = 1.0


class VocabRouter(nn.Module):
    """2-layer MLP: anchor hidden state -> K group logits."""

    def __init__(self, hidden_size: int, num_groups: int, width: int = 1024):
        super().__init__()
        self.hidden_size, self.num_groups, self.width = hidden_size, num_groups, width
        self.net = nn.Sequential(nn.Linear(hidden_size, width), nn.GELU(), nn.Linear(width, num_groups))

    def forward(self, anchor_hidden: torch.Tensor) -> torch.Tensor:
        return self.net(anchor_hidden)


def save_router(path: Path, router: VocabRouter, groups_file: Path, extra: dict | None = None) -> None:
    payload = {"format": ROUTER_FORMAT, "hidden_size": router.hidden_size, "num_groups": router.num_groups,
               "width": router.width, "groups_file": str(groups_file),
               "state": {k: v.detach().cpu() for k, v in router.state_dict().items()}, **(extra or {})}
    tmp = Path(path).with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_router(path: Path) -> VocabRouter:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != ROUTER_FORMAT:
        raise ValueError(f"{path}: not a {ROUTER_FORMAT} file")
    router = VocabRouter(payload["hidden_size"], payload["num_groups"], payload["width"])
    router.load_state_dict(payload["state"])
    return router


class RouteTables(nn.Module):
    """Device-resident group tables: membership [V, K], shared mask [V], static mask [V]."""

    def __init__(self, token_group: torch.Tensor, num_groups: int, static_ids: torch.Tensor | None = None):
        super().__init__()
        token_group = token_group.long()
        vocab = token_group.numel()
        if int(token_group.max()) >= num_groups or int(token_group.min()) < -1:
            raise ValueError("token_group values must be -1 (shared) or in [0, K)")
        member = torch.zeros(vocab, num_groups)
        grouped = token_group >= 0
        member[torch.arange(vocab)[grouped], token_group[grouped]] = 1.0
        static = torch.zeros(vocab, dtype=torch.bool)
        if static_ids is not None:
            static[static_ids.long()] = True
        self.num_groups = num_groups
        self.register_buffer("member", member, persistent=False)            # [V, K] float
        self.register_buffer("shared", ~grouped, persistent=False)          # [V] bool
        self.register_buffer("group_of", token_group.clamp_min(0), persistent=False)
        self.register_buffer("grouped", grouped, persistent=False)
        self.register_buffer("static", static, persistent=False)


def block_labels(target_ids: torch.Tensor, valid: torch.Tensor, tables: RouteTables, gamma: float):
    """Needed groups per block and their position weights.

    target_ids, valid: [B, S] (target greedy draft ids, loss mask). Returns y [B, K] float
    (group needed by a valid slot) and w [B, K] (exp(-k/gamma) of the first such slot).
    """
    blocks, slots = target_ids.shape
    k = tables.num_groups
    needs = valid & tables.grouped[target_ids]                                       # [B, S]
    onehot = torch.zeros(blocks, slots, k, device=target_ids.device)
    onehot.scatter_(2, tables.group_of[target_ids].unsqueeze(-1), 1.0)
    onehot = onehot * needs.unsqueeze(-1)
    pos_w = torch.exp(-torch.arange(slots, device=target_ids.device, dtype=torch.float32) / gamma)
    y = onehot.amax(dim=1)
    w = (onehot * pos_w.view(1, slots, 1)).amax(dim=1)
    return y, w


def router_bce(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor, block_valid: torch.Tensor,
               pos_weight: float) -> torch.Tensor:
    """Weighted BCE averaged over groups and valid blocks."""
    weight = torch.where(y > 0, pos_weight * w, torch.ones_like(w))
    bce = binary_cross_entropy_with_logits(logits.float(), y, weight=weight, reduction="none").mean(dim=1)
    valid = block_valid.float()
    return (bce * valid).sum() / valid.sum().clamp_min(1.0)


def allowed_tokens(selected: torch.Tensor, tables: RouteTables, fallback: float) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, V] bool shortlist from [B, K] selected groups, with the full-head fallback."""
    allowed = tables.shared.unsqueeze(0) | (selected.float() @ tables.member.t() > 0)
    vocab = allowed.shape[1]
    full = allowed.sum(dim=1) > fallback * vocab
    allowed = allowed | full.unsqueeze(1)
    return allowed, full


def mask_logits(logits: torch.Tensor, allowed: torch.Tensor, blocks: int, slots: int) -> torch.Tensor:
    """[1, B*S, V] logits with every token outside the block's shortlist pushed to MASK_VALUE."""
    view = logits.view(blocks, slots, -1)
    masked = torch.where(allowed.unsqueeze(1), view, torch.full_like(view, MASK_VALUE))
    return masked.view(1, blocks * slots, -1)


def routed_dspark_forward(model, router: VocabRouter | None, tables: RouteTables, cfg: RouteConfig,
                          hidden_states, input_ids, loss_mask, verifier_last_hidden_states, document_ids,
                          position_ids=None, loss_config=None, gamma: float = 4.0, max_anchors: int = 3072,
                          confidence_head_alpha: float = 1.0, per_position_loss_weight: str = "fixed-exp-decay",
                          dpace_alpha: float = 0.5, **kwargs):
    """speculators DSparkDraftModel.forward with a block shortlist applied after the Markov bias.

    Returns (loss, metrics). The body up to the confidence head is DSparkDraftModel.forward
    (speculators/models/dspark/core.py) unchanged.
    """
    from speculators.models.dspark.core import _DEFAULT_LOSS_CONFIG
    from speculators.models.dspark.metrics import compute_metrics

    hidden, logits, targets, aligned_loss_mask, anchored_block_indices = model._backbone_forward(
        hidden_states, input_ids, loss_mask, verifier_last_hidden_states, document_ids, position_ids,
        max_anchors=max_anchors, **kwargs)
    num_blocks, block = max_anchors, model.block_size
    size = num_blocks * block
    block_tokens = input_ids[0, anchored_block_indices].view(num_blocks, block)
    if model.config.sample_from_anchor:
        prev_token_ids = block_tokens
    else:
        prev_token_ids = torch.cat([block_tokens[:, :1], block_tokens[:, :-1]], dim=1)
    hidden_blocks = hidden.view(num_blocks, block, -1)
    confidence_logits, prev_emb = None, None
    if model.markov_head is not None:
        prev_emb = model.markov_head.prev_embeddings(prev_token_ids)
        markov_bias = model.markov_head.block_bias(prev_token_ids=prev_token_ids, hidden_states=hidden_blocks,
                                                   prev_emb=prev_emb)
        logits = (logits.view(num_blocks, block, -1) + markov_bias).view(1, size, -1)
    if model.confidence_head is not None:
        if model.config.confidence_head_with_markov and prev_emb is not None:
            features = torch.cat([hidden_blocks, prev_emb.to(hidden_blocks.dtype)], dim=-1)
        else:
            features = hidden_blocks
        confidence_logits = model.confidence_head(features).reshape(1, size)

    # ---- routing -------------------------------------------------------------------------------
    valid = aligned_loss_mask.view(num_blocks, block).bool()
    block_valid = valid.any(dim=1)
    with torch.no_grad():
        target_ids = targets.detach().argmax(dim=-1).view(num_blocks, block)
        y, w = block_labels(target_ids, valid, tables, cfg.gamma)
    metrics_extra: dict[str, torch.Tensor] = {}
    router_loss = None
    if cfg.mode in ("router", "joint"):
        anchor_pos = anchored_block_indices.view(num_blocks, block)[:, 0]
        with torch.no_grad():
            anchor_hidden = model.verifier_norm(verifier_last_hidden_states[0, anchor_pos])
        route_logits = router(anchor_hidden.to(next(router.parameters()).dtype))
        router_loss = router_bce(route_logits, y, w, block_valid, cfg.pos_weight)
        selected = route_logits.detach().float().sigmoid() >= cfg.threshold
    elif cfg.mode == "oracle":
        selected = y > 0
    else:  # static
        selected = torch.zeros_like(y, dtype=torch.bool)
    with torch.no_grad():
        if cfg.mode == "static":
            infer_allowed = tables.static.unsqueeze(0).expand(num_blocks, -1)
            full = torch.zeros(num_blocks, dtype=torch.bool, device=y.device)
        else:
            infer_allowed, full = allowed_tokens(selected, tables, cfg.fallback)
        train_allowed = infer_allowed | allowed_tokens(y > 0, tables, 2.0)[0]   # + oracle groups, no fallback
        needed_ok = (infer_allowed.gather(1, target_ids) | ~valid).all(dim=1)
    cfg_loss = loss_config or _DEFAULT_LOSS_CONFIG
    common = dict(block_size=block, loss_config=cfg_loss, gamma=gamma, confidence_head_alpha=confidence_head_alpha,
                  per_position_loss_weight=per_position_loss_weight, dpace_alpha=dpace_alpha,
                  sample_from_anchor=model.config.sample_from_anchor)

    if cfg.mode == "router":   # draft frozen: no draft loss, metrics only
        loss = cfg.router_alpha * router_loss
        with torch.no_grad():
            _, metrics = compute_metrics(mask_logits(logits, infer_allowed, num_blocks, block), targets,
                                         confidence_logits, aligned_loss_mask, **common)
        metrics = {k: v for k, v in metrics.items() if not _is_loss_key(k)}
    else:
        train_logits = mask_logits(logits, train_allowed, num_blocks, block)
        train_targets = mask_logits(targets, train_allowed, num_blocks, block)
        loss, train_metrics = compute_metrics(train_logits, train_targets, confidence_logits, aligned_loss_mask,
                                              **common)
        if router_loss is not None:
            loss = loss + cfg.router_alpha * router_loss
        with torch.no_grad():
            _, metrics = compute_metrics(mask_logits(logits.detach(), infer_allowed, num_blocks, block), targets,
                                         None if confidence_logits is None else confidence_logits.detach(),
                                         aligned_loss_mask, **common)
        metrics = {k: v for k, v in metrics.items() if not _is_loss_key(k)}
        metrics.update({k: v for k, v in train_metrics.items() if _is_loss_key(k)})

    with torch.no_grad():
        nb = block_valid.float()
        n_valid = nb.sum().clamp_min(1.0)
        vocab = infer_allowed.shape[1]
        metrics_extra["route_shortlist_frac_sum"] = (infer_allowed.float().sum(dim=1) / vocab * nb).sum()
        metrics_extra["route_fallback_sum"] = (full.float() * nb).sum()
        metrics_extra["route_recall_sum"] = (needed_ok.float() * nb).sum()
        metrics_extra["route_groups_sum"] = (selected.float().sum(dim=1) * nb).sum()
        metrics_extra["route_needed_groups_sum"] = (y.sum(dim=1) * nb).sum()
        for name in ("route_shortlist_frac", "route_fallback", "route_recall", "route_groups",
                     "route_needed_groups"):
            metrics_extra[f"{name}_total"] = n_valid
        if router_loss is not None:
            metrics_extra["route_bce_sum"] = router_loss.detach()
            metrics_extra["route_bce_total"] = torch.ones((), device=y.device)
    metrics.update(metrics_extra)
    if cfg.mode == "router":
        metrics["loss_sum"] = loss.detach()
        metrics["loss_total"] = torch.ones((), device=y.device)
    return loss, metrics


def _is_loss_key(key: str) -> bool:
    base = key[:-4] if key.endswith("_sum") else key[:-6] if key.endswith("_total") else key
    return base in ("loss", "ce", "tv", "kl_div", "confidence_loss", "fused_kl_div", "reverse_kl_div", "js_div")

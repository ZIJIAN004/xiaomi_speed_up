#!/usr/bin/env python3
"""Per-stage GPU timing of one DSpark draft round: dense heads vs a block-routed shortlist.

One round of the draft, as vLLM's DSpark speculator runs it
(vllm/v1/worker/gpu/spec_decode/dspark/speculator.py, _sample_sequential + _sample_markov_chain):

  fc          aux target features of the newly accepted tokens -> draft hidden (fc + hidden_norm)
  backbone    the draft decoder layers: 15 block queries over the cached context + the block
  router      (routed only) 2-layer MLP on the anchor hidden -> K group probabilities -> shortlist index
  head        final norm + lm_head on all 15 positions (routed: only the shortlist rows)
  markov      15 SEQUENTIAL steps: W1[prev] -> W2 bias -> + base logits -> argmax -> d2t -> prev
  confidence  confidence head on [hidden; markov embed]

Head variants (--variants):
  dense:<V>   full head of V draft tokens (114688 = official DSpark vocabulary, 1920 = task vocabulary)
  routed      the 1920 vocabulary split by a grouping file: shared rows + up to --max-groups groups
              per block, rows reordered so every group is contiguous, gathered into a fixed
              [B, Nmax] shortlist (Nmax = shared + max_groups * largest group), padding at -inf.

Timing: every stage between two CUDA events, --warmup rounds first, then --repeat rounds; median
and p90 in microseconds. ``--graph`` also captures the whole round in one CUDA graph and times its
replay (no per-stage split inside a graph; this is the launch-free cost vLLM gets when it captures).
``--count-kernels`` counts the CUDA kernels of one eager round with torch.profiler.

Weights are random with the exact shapes of the draft config, the grouping file and the router file:
the cost of a matmul, an argmax or a gather does not depend on the values, and no stage branches on
data (the shortlist has a fixed size). RoPE and the target model are left out. ``--check`` runs the
routed chain against a dense chain with the same shortlist as a logit mask, in float32, and fails
when any draft token differs.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

STAGES = ("fc", "backbone", "router", "head", "markov", "confidence")


# ---------------------------------------------------------------------------------------------
# shapes and weights
# ---------------------------------------------------------------------------------------------
@dataclass
class DraftShape:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    fc_in: int
    markov_rank: int
    block: int
    verifier_vocab: int
    eps: float

    @classmethod
    def from_config(cls, path: Path) -> "DraftShape":
        cfg = json.loads(Path(path).read_text())
        dflash = cfg.get("dflash_config", {})
        hidden = cfg["hidden_size"]
        return cls(hidden=hidden, layers=cfg["num_hidden_layers"], heads=cfg["num_attention_heads"],
                   kv_heads=cfg["num_key_value_heads"], head_dim=cfg.get("head_dim", hidden // cfg["num_attention_heads"]),
                   intermediate=cfg["intermediate_size"], fc_in=hidden * len(dflash.get("target_layer_ids", [0] * 5)),
                   markov_rank=cfg.get("markov_rank", dflash.get("markov_rank", 256)), block=cfg.get("block_size", 15),
                   verifier_vocab=cfg["vocab_size"], eps=cfg.get("rms_norm_eps", 1e-6))


def rand(*shape, device, dtype, scale=None):
    scale = scale if scale is not None else 1.0 / math.sqrt(shape[-1])
    return (torch.randn(*shape, device=device, dtype=torch.float32) * scale).to(dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * weight


class Backbone:
    """fc + draft decoder layers (Qwen3 layout, GQA, q/k norm; no RoPE) over a preallocated KV cache."""

    def __init__(self, s: DraftShape, batch: int, context: int, accepted: int, device, dtype):
        self.s, self.batch, self.context, self.accepted = s, batch, context, accepted
        h, d = s.hidden, s.head_dim
        self.fc = rand(h, s.fc_in, device=device, dtype=dtype)
        self.hidden_norm = torch.ones(h, device=device, dtype=dtype)
        self.layers = [dict(
            ln1=torch.ones(h, device=device, dtype=dtype), ln2=torch.ones(h, device=device, dtype=dtype),
            q=rand(s.heads * d, h, device=device, dtype=dtype), k=rand(s.kv_heads * d, h, device=device, dtype=dtype),
            v=rand(s.kv_heads * d, h, device=device, dtype=dtype), o=rand(h, s.heads * d, device=device, dtype=dtype),
            qn=torch.ones(d, device=device, dtype=dtype), kn=torch.ones(d, device=device, dtype=dtype),
            gate=rand(s.intermediate, h, device=device, dtype=dtype), up=rand(s.intermediate, h, device=device, dtype=dtype),
            down=rand(h, s.intermediate, device=device, dtype=dtype)) for _ in range(s.layers)]
        total = context + accepted + s.block
        self.k_cache = [rand(batch, s.kv_heads, total, d, device=device, dtype=dtype, scale=1.0) for _ in range(s.layers)]
        self.v_cache = [rand(batch, s.kv_heads, total, d, device=device, dtype=dtype, scale=1.0) for _ in range(s.layers)]
        # static inputs of one round
        self.aux = rand(batch, accepted, s.fc_in, device=device, dtype=dtype, scale=1.0)
        self.block_in = rand(batch, s.block, h, device=device, dtype=dtype, scale=1.0)

    def project_context(self) -> torch.Tensor:
        return rms_norm(self.aux @ self.fc.t(), self.hidden_norm, self.s.eps)          # [B, A, H]

    def forward(self, ctx_hidden: torch.Tensor) -> torch.Tensor:
        s, b, a, n = self.s, self.batch, self.accepted, self.s.block
        start = self.context
        x = self.block_in
        for li, w in enumerate(self.layers):
            hx = rms_norm(x, w["ln1"], s.eps)
            kv_in = torch.cat([ctx_hidden, hx], dim=1)                                    # [B, A+N, H]
            q = (hx @ w["q"].t()).view(b, n, s.heads, s.head_dim)
            k = (kv_in @ w["k"].t()).view(b, a + n, s.kv_heads, s.head_dim)
            v = (kv_in @ w["v"].t()).view(b, a + n, s.kv_heads, s.head_dim)
            q = rms_norm(q, w["qn"], s.eps).transpose(1, 2)
            k = rms_norm(k, w["kn"], s.eps).transpose(1, 2)
            self.k_cache[li][:, :, start:start + a + n] = k
            self.v_cache[li][:, :, start:start + a + n] = v.transpose(1, 2)
            att = F.scaled_dot_product_attention(q, self.k_cache[li], self.v_cache[li], enable_gqa=True)
            x = x + att.transpose(1, 2).reshape(b, n, s.heads * s.head_dim) @ w["o"].t()
            hx = rms_norm(x, w["ln2"], s.eps)
            x = x + (F.silu(hx @ w["gate"].t()) * (hx @ w["up"].t())) @ w["down"].t()
        return x                                                                           # [B, N, H]


# ---------------------------------------------------------------------------------------------
# heads
# ---------------------------------------------------------------------------------------------
class DenseHead:
    """lm_head [V, H] + Markov W1 [V_target, r] / W2 [V, r] + d2t [V], greedy chain."""

    def __init__(self, s: DraftShape, vocab: int, device, dtype, gen_d2t: torch.Tensor | None = None):
        self.s, self.vocab = s, vocab
        self.norm = torch.ones(s.hidden, device=device, dtype=dtype)
        self.lm = rand(vocab, s.hidden, device=device, dtype=dtype)
        self.w1 = rand(s.verifier_vocab, s.markov_rank, device=device, dtype=dtype, scale=1.0)
        self.w2 = rand(vocab, s.markov_rank, device=device, dtype=dtype)
        self.d2t = (gen_d2t if gen_d2t is not None
                    else torch.randperm(s.verifier_vocab, device=device)[:vocab]).to(device)
        self.conf = rand(1, s.hidden + s.markov_rank, device=device, dtype=dtype)

    def base_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return rms_norm(hidden, self.norm, self.s.eps) @ self.lm.t()                     # [B, N, V]

    def chain(self, base: torch.Tensor, prev: torch.Tensor, allowed: torch.Tensor | None = None):
        """Greedy Markov chain. ``allowed`` [B, V] bool masks the logits (reference of the routed head)."""
        out, embeds = [], []
        for i in range(self.s.block):
            emb = self.w1[prev]                                                            # [B, r]
            logits = base[:, i] + emb @ self.w2.t()
            if allowed is not None:
                logits = logits.masked_fill(~allowed, float("-inf"))
            prev = self.d2t[logits.argmax(dim=-1)]
            out.append(prev)
            embeds.append(emb)
        return torch.stack(out, dim=1), torch.stack(embeds, dim=1)

    def confidence(self, hidden: torch.Tensor, embeds: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(torch.cat([hidden, embeds.to(hidden.dtype)], dim=-1) @ self.conf.t()).squeeze(-1)


class RoutedHead:
    """The rows of a dense head reordered shared-first / group-contiguous, read through a fixed shortlist."""

    def __init__(self, dense: DenseHead, token_group: torch.Tensor, num_groups: int, max_groups: int,
                 router_width: int, threshold: float, device, dtype):
        s = dense.s
        self.s, self.dense, self.threshold = s, dense, threshold
        token_group = token_group.to(device).long()
        if token_group.numel() != dense.vocab:
            raise ValueError(f"grouping has {token_group.numel()} ids, head has {dense.vocab}")
        self.num_groups, self.max_groups = num_groups, min(max_groups, num_groups)
        # shared (-1) first, then group 0..K-1; stable keeps the id order inside a group
        self.perm = torch.sort(token_group, stable=True).indices
        self.lm_r, self.w2_r, self.d2t_r = dense.lm[self.perm], dense.w2[self.perm], dense.d2t[self.perm]
        sizes = torch.bincount(token_group[token_group >= 0], minlength=num_groups)
        self.shared = int((token_group < 0).sum())
        self.group_size = sizes
        self.group_start = self.shared + torch.cumsum(sizes, 0) - sizes
        self.cap = int(sizes.max())
        self.nmax = self.shared + self.max_groups * self.cap
        self.r1 = rand(router_width, s.hidden, device=device, dtype=dtype)
        self.b1 = torch.zeros(router_width, device=device, dtype=dtype)
        self.r2 = rand(num_groups, router_width, device=device, dtype=dtype)
        self.b2 = torch.zeros(num_groups, device=device, dtype=dtype)
        self.shared_idx = torch.arange(self.shared, device=device)
        self.slot = torch.arange(self.cap, device=device)

    def route(self, anchor_hidden: torch.Tensor) -> torch.Tensor:
        return F.gelu(anchor_hidden @ self.r1.t() + self.b1) @ self.r2.t() + self.b2       # [B, K] logits

    def shortlist(self, route_logits: torch.Tensor):
        """[B, Nmax] reordered row ids and [B, Nmax] validity; the top max_groups groups over threshold."""
        b = route_logits.shape[0]
        probs, gid = route_logits.float().sigmoid().topk(self.max_groups, dim=-1)        # [B, G]
        selected = probs >= self.threshold
        rows = self.group_start[gid].unsqueeze(-1) + self.slot                           # [B, G, cap]
        valid = selected.unsqueeze(-1) & (self.slot < self.group_size[gid].unsqueeze(-1))
        rows = torch.where(valid, rows, torch.zeros_like(rows))
        idx = torch.cat([self.shared_idx.expand(b, -1), rows.flatten(1)], dim=1)
        ok = torch.cat([torch.ones(b, self.shared, dtype=torch.bool, device=idx.device), valid.flatten(1)], dim=1)
        return idx, ok

    def base_logits(self, hidden: torch.Tensor, idx: torch.Tensor, ok: torch.Tensor):
        normed = rms_norm(hidden, self.dense.norm, self.s.eps)
        base = torch.einsum("bsh,bnh->bsn", normed, self.lm_r[idx])                       # [B, N, Nmax]
        return base.masked_fill(~ok.unsqueeze(1), float("-inf")), self.w2_r[idx]          # W2 rows [B, Nmax, r]

    def chain(self, base: torch.Tensor, w2_sel: torch.Tensor, idx: torch.Tensor, prev: torch.Tensor):
        out, embeds = [], []
        for i in range(self.s.block):
            emb = self.dense.w1[prev]
            logits = base[:, i] + torch.einsum("br,bnr->bn", emb, w2_sel)
            row = idx.gather(1, logits.argmax(dim=-1, keepdim=True)).squeeze(1)
            prev = self.d2t_r[row]
            out.append(prev)
            embeds.append(emb)
        return torch.stack(out, dim=1), torch.stack(embeds, dim=1)

    def allowed_dense(self, idx: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        """[B, V] bool over ORIGINAL draft ids, for the dense reference chain."""
        # accumulate: padding slots point at row 0 with ok=False and must not clear a real entry there
        hits = torch.zeros(idx.shape[0], self.dense.vocab, dtype=torch.int32, device=idx.device)
        hits.scatter_add_(1, self.perm[idx], ok.to(torch.int32))
        return hits > 0


# ---------------------------------------------------------------------------------------------
# one round
# ---------------------------------------------------------------------------------------------
class Round:
    def __init__(self, backbone: Backbone, head, routed: bool, anchor_tokens: torch.Tensor):
        self.bb, self.head, self.routed, self.prev0 = backbone, head, routed, anchor_tokens
        self.anchor_hidden = rand(backbone.batch, backbone.s.hidden, device=anchor_tokens.device,
                                  dtype=backbone.block_in.dtype, scale=1.0)

    def run(self, marks=None):
        """One round; ``marks(stage)`` records a CUDA event at the END of each stage (None = untimed)."""
        mark = marks or (lambda _name: None)
        ctx = self.bb.project_context(); mark("fc")
        hidden = self.bb.forward(ctx); mark("backbone")
        if self.routed:
            idx, ok = self.head.shortlist(self.head.route(self.anchor_hidden)); mark("router")
            base, w2_sel = self.head.base_logits(hidden, idx, ok); mark("head")
            tokens, embeds = self.head.chain(base, w2_sel, idx, self.prev0); mark("markov")
            conf = self.head.dense.confidence(hidden, embeds); mark("confidence")
        else:
            mark("router")
            base = self.head.base_logits(hidden); mark("head")
            tokens, embeds = self.head.chain(base, self.prev0); mark("markov")
            conf = self.head.confidence(hidden, embeds); mark("confidence")
        return tokens, conf


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def time_eager(rnd: Round, warmup: int, repeat: int) -> dict[str, dict[str, float]]:
    for _ in range(warmup):
        rnd.run()
    torch.cuda.synchronize()
    per_stage = {k: [] for k in (*STAGES, "total")}
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        events: list[tuple[str, torch.cuda.Event]] = []

        def mark(name):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            events.append((name, ev))

        start.record()
        rnd.run(mark)
        torch.cuda.synchronize()
        last = start
        for name, ev in events:
            per_stage[name].append(1000.0 * last.elapsed_time(ev))
            last = ev
        per_stage["total"].append(1000.0 * start.elapsed_time(events[-1][1]))
    return {k: {"median_us": percentile(v, 0.5), "p90_us": percentile(v, 0.9)} for k, v in per_stage.items()}


def time_graph(rnd: Round, warmup: int, repeat: int) -> dict[str, float]:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            rnd.run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rnd.run()
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        times.append(1000.0 * a.elapsed_time(b))
    return {"median_us": percentile(times, 0.5), "p90_us": percentile(times, 0.9)}


def count_kernels(rnd: Round) -> int:
    from torch.profiler import ProfilerActivity, profile

    rnd.run()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        rnd.run()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


# ---------------------------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------------------------
def check_routed(s: DraftShape, token_group: torch.Tensor, num_groups: int, max_groups: int, router_width: int,
                 threshold: float, device, batch: int = 8, trials: int = 4, seed: int = 0) -> dict:
    """Routed chain == dense chain masked to the same shortlist (float32, several router draws)."""
    torch.manual_seed(seed)
    dense = DenseHead(s, token_group.numel(), device, torch.float32)
    routed = RoutedHead(dense, token_group, num_groups, max_groups, router_width, threshold, device, torch.float32)
    mismatches, sizes = 0, []
    for t in range(trials):
        hidden = rand(batch, s.block, s.hidden, device=device, dtype=torch.float32, scale=1.0)
        prev = dense.d2t[torch.randint(dense.vocab, (batch,), device=device)]
        # vary the router input scale so 0, some and max_groups groups get selected
        anchor = rand(batch, s.hidden, device=device, dtype=torch.float32, scale=0.5 + 2.0 * t)
        idx, ok = routed.shortlist(routed.route(anchor))
        base, w2_sel = routed.base_logits(hidden, idx, ok)
        got, _ = routed.chain(base, w2_sel, idx, prev)
        want, _ = dense.chain(dense.base_logits(hidden), prev, routed.allowed_dense(idx, ok))
        mismatches += int((got != want).sum())
        sizes.append(float(ok.sum(dim=1).float().mean()))
    return {"mismatched_tokens": mismatches, "checked_tokens": trials * batch * s.block,
            "mean_shortlist": sum(sizes) / len(sizes)}


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft-config", type=Path, required=True, help="config.json of the (small-vocab) draft")
    p.add_argument("--groups", type=Path, default=None, help="grouping file (vocab_common format); needed by 'routed'")
    p.add_argument("--router", type=Path, default=None, help="router.pt: only its width is read (default 1024)")
    p.add_argument("--variants", nargs="+", default=["dense:114688", "dense:1920", "routed"])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16], help="requests per round")
    p.add_argument("--context", type=int, nargs="+", default=[1024, 4096], help="cached context tokens")
    p.add_argument("--accepted", type=int, default=16, help="new context tokens projected by fc per round")
    p.add_argument("--max-groups", type=int, default=2, help="groups a block may add to the shared rows")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--repeat", type=int, default=300)
    p.add_argument("--graph", action="store_true", help="also time a CUDA-graph replay of the whole round")
    p.add_argument("--count-kernels", action="store_true", help="CUDA kernels per eager round (torch.profiler)")
    p.add_argument("--check", action="store_true", help="routed == masked dense, float32, before timing")
    p.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True, help="JSON results")
    args = p.parse_args(argv)
    if "routed" in args.variants and args.groups is None:
        p.error("variant 'routed' needs --groups")
    for v in args.variants:
        if v != "routed" and not (v.startswith("dense:") and v.split(":", 1)[1].isdigit()):
            p.error(f"variant must be dense:<V> or routed, got {v}")
    return args


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA device")
    device, dtype = torch.device("cuda"), getattr(torch, args.dtype)
    s = DraftShape.from_config(args.draft_config)
    groups = None
    if args.groups is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from vocab_common import load_groups
        groups = load_groups(args.groups)
    router_width = 1024
    if args.router is not None:
        router_width = int(torch.load(args.router, map_location="cpu", weights_only=False)["width"])

    results = {"commit": git_commit(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
               "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "shape": vars(s), "runs": []}
    if groups is not None and args.check:
        token_group = torch.from_numpy(groups["token_group"])
        results["check"] = check_routed(s, token_group, groups["num_groups"], args.max_groups, router_width,
                                        args.threshold, device, seed=args.seed)
        print(f"check: {results['check']}", flush=True)
        if results["check"]["mismatched_tokens"]:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2))
            raise SystemExit("routed head disagrees with the masked dense head")

    for batch in args.batch:
        for context in args.context:
            torch.manual_seed(args.seed)
            backbone = Backbone(s, batch, context, args.accepted, device, dtype)
            for variant in args.variants:
                if variant == "routed":
                    token_group = torch.from_numpy(groups["token_group"])
                    dense = DenseHead(s, token_group.numel(), device, dtype)
                    head = RoutedHead(dense, token_group, groups["num_groups"], args.max_groups, router_width,
                                      args.threshold, device, dtype)
                    vocab, scored = token_group.numel(), head.nmax
                else:
                    vocab = int(variant.split(":", 1)[1])
                    head, scored = DenseHead(s, vocab, device, dtype), vocab
                anchor = head.dense.d2t[:batch].clone() if variant == "routed" else head.d2t[:batch].clone()
                rnd = Round(backbone, head, variant == "routed", anchor)
                started = time.perf_counter()
                with torch.inference_mode():
                    run = {"variant": variant, "batch": batch, "context": context, "draft_vocab": vocab,
                           "scored_rows": scored, "eager": time_eager(rnd, args.warmup, args.repeat)}
                    if args.graph:
                        run["graph"] = time_graph(rnd, args.warmup, args.repeat)
                    if args.count_kernels:
                        run["kernels"] = count_kernels(rnd)
                run["wall_s"] = time.perf_counter() - started
                results["runs"].append(run)
                eager = run["eager"]
                line = " ".join(f"{k}={eager[k]['median_us']:.0f}" for k in (*STAGES, "total"))
                extra = f" graph={run['graph']['median_us']:.0f}" if "graph" in run else ""
                extra += f" kernels={run['kernels']}" if "kernels" in run else ""
                print(f"B={batch} ctx={context} {variant:<13} rows={scored:<6} us(median): {line}{extra}", flush=True)
                del head, rnd
            del backbone
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

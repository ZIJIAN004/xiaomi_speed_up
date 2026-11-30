"""CPU tests of bench_draft_round.py (shortlist construction and routed == masked dense)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_draft_round import DenseHead, DraftShape, RoutedHead, check_routed  # noqa: E402

SHAPE = DraftShape(hidden=32, layers=1, heads=2, kv_heads=1, head_dim=16, intermediate=64, fc_in=64,
                   markov_rank=8, block=5, verifier_vocab=500, eps=1e-6)


def grouping(vocab=60, shared=10, groups=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    token_group = torch.randint(groups, (vocab,), generator=g)
    token_group[torch.randperm(vocab, generator=g)[:shared]] = -1
    return token_group


class ShortlistTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tg = grouping()
        self.dense = DenseHead(SHAPE, self.tg.numel(), "cpu", torch.float32)
        self.routed = RoutedHead(self.dense, self.tg, 4, 2, 16, 0.5, "cpu", torch.float32)

    def test_reorder_is_shared_then_contiguous_groups(self):
        reordered = self.tg[self.routed.perm]
        self.assertTrue(bool((reordered[:self.routed.shared] == -1).all()))
        self.assertTrue(bool((reordered[self.routed.shared:].diff() >= 0).all()))
        for k in range(4):
            start, size = int(self.routed.group_start[k]), int(self.routed.group_size[k])
            self.assertTrue(bool((reordered[start:start + size] == k).all()))

    def test_shortlist_holds_exactly_shared_and_selected_groups(self):
        logits = torch.tensor([[5.0, -5.0, 4.0, -5.0], [-5.0, -5.0, -5.0, -5.0]])
        idx, ok = self.routed.shortlist(logits)
        self.assertEqual(idx.shape[1], self.routed.nmax)
        allowed = self.routed.allowed_dense(idx, ok)
        want0 = (self.tg == -1) | (self.tg == 0) | (self.tg == 2)
        self.assertTrue(torch.equal(allowed[0], want0))
        self.assertTrue(torch.equal(allowed[1], self.tg == -1))   # nothing over threshold: shared only

    def test_routed_chain_matches_masked_dense(self):
        result = check_routed(SHAPE, self.tg, 4, 2, 16, 0.5, "cpu", batch=6, trials=4)
        self.assertEqual(result["mismatched_tokens"], 0)
        self.assertGreater(result["checked_tokens"], 0)


if __name__ == "__main__":
    unittest.main()

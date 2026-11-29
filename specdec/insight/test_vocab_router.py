"""CPU checks for vocab_router.py (tiny DSpark draft and fake target from the dspark tests).

Run in the minicpm_ocr env:  python -m unittest specdec/insight/test_vocab_router.py
Covers: router labels and position weights, shortlist + full-head fallback, the
weighted BCE, the routed forward reproducing DSparkDraftModel.forward exactly when
the shortlist is the whole vocabulary, masking (a token outside the shortlist is
never proposed), oracle recall, and which tensors get gradients in each mode.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch._dynamo

torch._dynamo.config.disable = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "dspark"))
import minicpm_dspark as md  # noqa: E402
from test_dspark_pipeline import D_VOCAB, V, FakeTarget, make_official_dir  # noqa: E402
from vocab_router import (  # noqa: E402
    MASK_VALUE, RouteConfig, RouteTables, VocabRouter, allowed_tokens, block_labels, mask_logits,
    routed_dspark_forward, router_bce,
)


class LabelTest(unittest.TestCase):
    def setUp(self):
        # 6 tokens: 0,1 shared; 2,3 -> group 0; 4 -> group 1; 5 -> group 2
        self.tables = RouteTables(torch.tensor([-1, -1, 0, 0, 1, 2]), 3)

    def test_labels_and_first_slot_weight(self):
        target = torch.tensor([[0, 4, 2, 4], [1, 1, 1, 5]])
        valid = torch.tensor([[True, True, True, True], [True, True, True, False]])
        y, w = block_labels(target, valid, self.tables, gamma=4.0)
        self.assertEqual(y.tolist(), [[1, 1, 0], [0, 0, 0]])      # slot 3 of block 1 is masked out
        e = torch.exp(-torch.arange(4.0) / 4.0)
        self.assertAlmostEqual(float(w[0, 0]), float(e[2]), places=6)   # group 0 first needed at slot 2
        self.assertAlmostEqual(float(w[0, 1]), float(e[1]), places=6)   # group 1 first needed at slot 1

    def test_allowed_and_fallback(self):
        selected = torch.tensor([[True, False, False], [False, False, False], [True, True, True]])
        allowed, full = allowed_tokens(selected, self.tables, fallback=0.7)
        self.assertEqual(allowed[0].tolist(), [True, True, True, True, False, False])
        self.assertEqual(allowed[1].tolist(), [True, True, False, False, False, False])
        self.assertTrue(bool(allowed[2].all()))
        self.assertEqual(full.tolist(), [False, False, True])          # 6/6 > 0.7
        _, full = allowed_tokens(selected, self.tables, fallback=1.0)
        self.assertEqual(full.tolist(), [False, False, False])

    def test_mask_and_bce(self):
        logits = torch.zeros(1, 4, 6)
        allowed = torch.tensor([[True, False, True, False, False, False], [True] * 6])
        out = mask_logits(logits, allowed, blocks=2, slots=2)
        self.assertEqual(out[0, 0].tolist(), [0, MASK_VALUE, 0, MASK_VALUE, MASK_VALUE, MASK_VALUE])
        self.assertEqual(out[0, 3].tolist(), [0.0] * 6)
        y = torch.tensor([[1.0, 0.0]])
        w = torch.tensor([[0.5, 0.0]])
        logit = torch.tensor([[0.0, 0.0]])
        # weights: positive 10*0.5 = 5, negative 1; BCE(0) = log 2 each -> (5 + 1) log2 / 2
        loss = router_bce(logit, y, w, torch.tensor([True]), pos_weight=10.0)
        self.assertAlmostEqual(float(loss), 3 * float(torch.log(torch.tensor(2.0))), places=5)


class RoutedForwardTest(unittest.TestCase):
    def setUp(self):
        from speculators.models.dspark import DSparkDraftModel
        torch.manual_seed(3)
        target = FakeTarget().eval()
        with tempfile.TemporaryDirectory() as tmp:
            self.draft = md.load_official_draft(make_official_dir(Path(tmp)), attn_impl="eager")
        md.attach_verifier(self.draft, target, "checkpoint")
        md.configure_trainable(self.draft.model, train_lm_head=False)
        self.model = self.draft.model
        self.input_ids = torch.randint(0, V - 1, (1, 32))
        loss_mask = torch.zeros(1, 32, dtype=torch.bool)
        loss_mask[:, 6:26] = True
        feats = md.TargetFeatureExtractor(target, self.model.config.aux_hidden_state_layer_ids)(
            {"input_ids": self.input_ids})
        self.batch = md.draft_inputs(feats, self.input_ids, loss_mask)
        self.kwargs, _ = DSparkDraftModel.get_trainer_kwargs(
            loss_fn='{"ce": 0.1, "tv": 0.9}', loss_implementation="eager", max_anchors=6)
        # 30 draft ids: first 6 shared, the rest round-robin over 4 groups
        token_group = torch.full((D_VOCAB,), -1)
        token_group[6:] = torch.arange(D_VOCAB - 6) % 4
        self.token_group = token_group

    def plain(self):
        torch.manual_seed(11)
        _, loss, metrics = self.model(**self.batch, **self.kwargs)
        return loss, md.reduce_metrics({k: float(v) for k, v in metrics.items()})

    def routed(self, cfg, tables, router=None):
        torch.manual_seed(11)   # same anchors as plain()
        loss, metrics = routed_dspark_forward(self.model, router, tables, cfg, **self.batch, **self.kwargs)
        return loss, md.reduce_metrics({k: float(v) for k, v in metrics.items()})

    def test_full_shortlist_reproduces_dspark(self):
        tables = RouteTables(self.token_group, 4, static_ids=torch.arange(D_VOCAB))
        loss_r, m_r = self.routed(RouteConfig(mode="static"), tables)
        loss_p, m_p = self.plain()
        self.assertTrue(torch.allclose(loss_r, loss_p, atol=1e-6))
        for key in ("eal", "accept_len", "accept_rate", "full_acc", "loss"):
            self.assertAlmostEqual(m_r[key], m_p[key], places=5, msg=key)
        self.assertAlmostEqual(m_r["route_shortlist_frac"], 1.0)
        self.assertAlmostEqual(m_r["route_recall"], 1.0)

    def test_oracle_recall_and_masking(self):
        tables = RouteTables(self.token_group, 4)
        _, m = self.routed(RouteConfig(mode="oracle", fallback=1.0), tables)
        self.assertAlmostEqual(m["route_recall"], 1.0)
        self.assertLessEqual(m["route_shortlist_frac"], 1.0)
        # static shortlist of the shared ids only: the proposal is always a shared id
        static = RouteTables(self.token_group, 4, static_ids=torch.arange(6))
        logits = torch.randn(1, 12, D_VOCAB)
        allowed = static.static.unsqueeze(0).expand(6, -1)
        pred = mask_logits(logits, allowed, 6, 2).argmax(-1)
        self.assertTrue(bool((pred < 6).all()))

    def test_gradients_per_mode(self):
        tables = RouteTables(self.token_group, 4)
        hidden = self.model.config.transformer_layer_config.hidden_size
        torch.manual_seed(5)
        router = VocabRouter(hidden, 4, width=16)
        # joint: router and draft both learn
        loss, m = self.routed(RouteConfig(mode="joint", threshold=0.5), tables, router)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in router.parameters()))
        trained = [n for n, p in self.model.named_parameters() if p.requires_grad]
        self.assertTrue(all(self.model.get_parameter(n).grad is not None for n in trained))
        self.assertIn("route_bce", m)
        # router: draft frozen, loss is the router BCE only
        self.model.zero_grad(set_to_none=True)
        router.zero_grad(set_to_none=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        loss, m = self.routed(RouteConfig(mode="router"), tables, router)
        loss.backward()
        self.assertAlmostEqual(float(loss), m["route_bce"], places=5)
        self.assertTrue(all(p.grad is not None for p in router.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertGreaterEqual(m["eal"], 1.0)


if __name__ == "__main__":
    unittest.main()

"""Server-only PyTorch checks. Never discovered by the standard-library selftest."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from jointgnn import train
from jointgnn.batch import Layout, pack
from jointgnn.evaluate import equivariance
from jointgnn.graphs import population, sample
from jointgnn.io import config
from jointgnn.neural import (graph_losses, labels_from_words, new_models, objective, planner_pick,
                             rollout, sync)
from jointgnn.plans import LEARNED, Panel, Unit
from jointgnn.stages import setup_device


class GPUChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device, _ = setup_device()
        cls.cfg = config()[0]["neural"]
        cls.items = [sample(4, (2,)), sample(4, (4,))]

    def test_marginal_exchange_and_paid_pairing(self):
        exe, _ = new_models(self.cfg, "weak", 0, self.device)
        def ids(seq):
            return torch.tensor(seq, dtype=torch.long, device=self.device)

        def scheme(right):
            return Layout(ids([0, 1]), ids(right), ids([0]), (ids([[1, 2]]),), 1)

        h = torch.zeros((4, self.cfg["state"]), device=self.device)
        h[1, 0] = h[3, 0] = 1.
        with torch.no_grad():
            for param in exe.joint.parameters():
                param.zero_()
            exe.joint[0].weight[0, 0] = 1.
            exe.joint[0].weight[0, h.size(1)] = 1.
            exe.joint[0].bias[0] = -1.
            exe.joint[2].weight[0, 0] = 1.
            a, b = scheme([2, 3]), scheme([3, 2])
            self.assertTrue(torch.equal(exe.marginal_sum(h, a), exe.marginal_sum(h, b)))
            self.assertEqual(exe.joint_sum(h, a)[0, 0].item(), 1.)
            self.assertEqual(exe.joint_sum(h, b)[0, 0].item(), 0.)

    def test_no_speculative_joint_or_cross_graph(self):
        exe, _ = new_models(self.cfg, "random", 0, self.device)
        x, y = pack(self.items, self.device)
        work = []
        hook = exe.joint.register_forward_pre_hook(lambda _, arg: work.append(len(arg[0])))
        with torch.no_grad():
            rollout(exe, None, x, "weak", 4, 1, words=["WWWW", "WWWW"])
            self.assertEqual(work, [])
            out = rollout(exe, None, x, "random", 4, 1, words=["WFWW", "WWWF"])
            self.assertEqual(work, [x.parts[0].left.numel(), x.parts[1].left.numel()])
            self.assertEqual(out.executed, ["WFWW", "WWWF"])
            hook.remove()
            full = exe.read(out.h, y)
            for i, item in enumerate(self.items):
                local, label = pack([item], self.device)
                one = rollout(exe, None, local, "random", 4, 1, words=[out.executed[i]])
                torch.testing.assert_close(full[i], exe.read(one.h, label)[0], atol=2e-5, rtol=1e-4)

    def test_precommit_and_cap(self):
        x, _ = pack(self.items, self.device)
        exe, policy = new_models(self.cfg, "preview_sup", 1, self.device)
        order = []
        hook1 = exe.update.register_forward_hook(lambda *args: order.append("step"))
        hook2 = policy.register_forward_hook(lambda *args: order.append("plan"))
        with torch.no_grad():
            rollout(exe, policy, x, "preview_sup", 4, 1)
            self.assertEqual(order, ["step", "plan", "step", "step", "step"])
            hook1.remove()
            hook2.remove()

            def always(X, h, t, rounds, k, remaining):
                return h.new_ones((X.size,))
            out = rollout(exe, always, x, "online_sup", 4, 1)
            self.assertEqual(out.requested, ["WFFF", "WFFF"])
            self.assertEqual(out.executed, ["WFWW", "WFWW"])
            self.assertEqual(out.blocked, ["0011", "0011"])
            ties, prob = planner_pick(torch.zeros((2, 5), device=self.device), 2, False)
            self.assertIsNone(prob)
            self.assertEqual(ties.tolist(), [[True, True, False, False, False]]*2)
            mask, prob = planner_pick(torch.zeros((2, 5), device=self.device), 2, True)
            self.assertEqual(mask.sum(1).tolist(), [2, 2])
            self.assertTrue(torch.isfinite(prob).all().item())

    def test_gradients_and_frozen_copy(self):
        x, y = pack(self.items, self.device)
        for method in LEARNED:
            for frozen in (True, False):
                with self.subTest(method=method, frozen=frozen):
                    exe, pol = new_models(self.cfg, method, 3, self.device, frozen=frozen)
                    out = rollout(exe, pol, x, method, 4, 1, stochastic=method.endswith("_pg"))
                    _, edge = graph_losses(exe, out, y)
                    lab = (labels_from_words(["WFWW", "WWWF"], self.device)
                           if method.endswith("_sup") else None)
                    loss, _ = objective(out, edge, lab, None, self.cfg)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss).item())
                    self.assertTrue(any(p.grad is not None for p in pol.parameters()))
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all().item()
                                        for p in list(pol.parameters()) + list(exe.parameters())))
                    self.assertEqual(any(p.grad is not None for p in exe.parameters()), not frozen)
                    with self.assertRaises(ValueError):
                        rollout(exe, pol, x, method, 4, 1, teacher=["WFWW", "WWWF"])

    @torch.no_grad()
    def test_permutation_and_uncovered_ties(self):
        unit = Unit("uniform", 1, 0)
        x, y = pack(self.items, self.device)
        for method in ("weak", "oracle", *LEARNED):
            exe, pol = new_models(self.cfg, method, 2, self.device)
            words = (["WWWW", "WWWW"] if method == "weak" else
                     ["WFWW", "WWWF"] if method == "oracle" else None)
            out = rollout(exe, pol, x, method, 4, 1, words=words)
            logits = exe.read(out.h, y)
            if method == "weak":
                torch.testing.assert_close(logits, logits[:, :1].expand_as(logits), rtol=0., atol=1e-5)
            eq = equivariance(exe, pol, x, y, out, logits, method, words, self.items, unit,
                              Panel(4), self.device)
            self.assertFalse(any(r["changed_schedule"] or r["changed_predictions"]
                                 or r["max_logit_change"] > 1e-5 for r in eq))

    def test_interrupted_epoch_replays(self):
        cfg = dict(self.cfg, val_D=5, epochs=2, batch=2, state=12, hidden=16, message=4, patience=2)
        unit = Unit("uniform", 1, 2)
        samples = {4: self.items}
        val = population(unit, Panel(5), "val")
        args = (cfg, unit, "refit", "online_pg", None, self.device, samples, val)
        store = train.snapshot
        def stop(path, data):
            store(path, data)
            if path.name == "last.pt":
                raise InterruptedError("intentional synthetic checkpoint interruption")

        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "direct", Path(td) / "resume"
            expected = train.fit(a, *args)
            with patch.object(train, "snapshot", stop), self.assertRaises(InterruptedError):
                train.fit(b, *args)
            resumed = train.fit(b, *args)
            for field in ("best_epoch", "val_acc", "train_calls", "epochs", "train_draws"):
                self.assertEqual(expected[field], resumed[field])
            for filename in ("epochs.csv", "best.pt"):
                self.assertTrue((a / "fits/refit-online_pg" / filename).is_file())
            states = [train.load_state(root / "fits/refit-online_pg/best.pt") for root in (a, b)]
            for name in ("executor", "policy"):
                for key in states[0][name]:
                    self.assertTrue(torch.equal(states[0][name][key], states[1][name][key]))


def memory_probe(device):
    """Exercise full-width training and longer evaluation shapes without fitting or selecting."""
    cfg = config()[0]["neural"]
    unit = Unit("uniform", 2, 0)
    for D, split, method in ((10, "train", "joint"), (24, "test", "joint")):
        items = population(unit, Panel(D), split)[:cfg["batch"]]
        torch.cuda.reset_peak_memory_stats(device)
        exe, policy = new_models(cfg, method, 0, device)
        x, y = pack(items, device, fresh=True)
        with torch.set_grad_enabled(split == "train"):
            out = rollout(exe, policy, x, method, D, 2, words=["F"*D]*x.size)
            _, losses = graph_losses(exe, out, y)
            if split == "train":
                losses.mean().backward()
        sync(device)
        print(f"Full-shape check D={D}, batch={x.size}, observed peak allocated "
              f"{torch.cuda.max_memory_allocated(device)/2**30:.3f} GiB", flush=True)
        del x, y, out, exe, policy, losses

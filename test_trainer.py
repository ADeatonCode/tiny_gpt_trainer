"""Check training data, saved models, early stopping, and resume behavior."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import trainer
from utils import CharDataset, TinyGPT


def saved_checkpoint(info):
    return {
        "model_state": trainer.cpu_copy(info["model"].state_dict()),
        "optimizer_state": trainer.cpu_copy(info["optimizer"].state_dict()),
        "stoi": dict(info["dataset"].stoi),
        **{key: trainer.cpu_copy(info[key]) for key in (
            "epoch_history", "next_epoch", "finished", "batch_count", "avg_batch_sec",
            "validation_signature", "best_val_loss", "best_model_state",
            "best_optimizer_state", "patience_reference", "val_climb_count",
        )},
    }


class TrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "text.txt"
        self.path.write_text("ab" * 100, encoding="utf-8")
        self.settings = dict(
            data_path=str(self.path), d_model=4, num_heads=1, num_layers=1,
            dim_feedforward=8, seq_len=3, max_seq=3, batch_size=10,
            epochs=3, dropout=0.0, learning_rate=0.001,
        )

    def test_split_each_file_and_reject_missing_vocabulary(self):
        train, val = trainer.split_training_text(["a" * 90 + "b" * 10, "c" * 90 + "d" * 10], 3)
        self.assertIn("b", val)
        self.assertIn("d", val)
        self.assertNotIn("b", train)
        with self.assertRaisesRegex(ValueError, "missing from the vocabulary"):
            CharDataset("abc", seq_len=1, stoi={"a": 0, "b": 1})
        with self.assertRaisesRegex(ValueError, "too short"):
            trainer.split_training_text(["short"], 3)

    def test_evaluate_weights_short_last_batch(self):
        class Scores(torch.nn.Module):
            def forward(self, x):
                return x.float()

        logits = torch.tensor([[2., 0.], [2., 0.], [0., 2.]])
        labels = torch.tensor([0, 0, 0])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        actual = trainer.evaluate(Scores(), loader, 2, torch.device("cpu"))
        self.assertAlmostEqual(actual, F.cross_entropy(logits, labels).item(), places=6)

    def test_cpu_training_caps_torch_threads(self):
        with patch.object(trainer.torch.cuda, "is_available", return_value=False), \
             patch.object(trainer.torch, "get_num_threads", return_value=4), \
             patch.object(trainer.torch, "set_num_threads") as set_threads, \
             patch.object(trainer, "evaluate", return_value=1.0):
            trainer.train_model(
                **self.settings,
                stop_callback=lambda: True,
            )
        set_threads.assert_called_once_with(2)

    def test_best_model_and_optimizer_survive_stop_and_resume(self):
        saved = []
        stops = iter([False, True])
        with patch.object(trainer, "VAL_EVERY_BATCHES", 1), \
             patch.object(trainer, "VAL_PATIENCE", 2), \
             patch.object(trainer, "evaluate", side_effect=[10.0, 1.0, 2.0]):
            result = trainer.train_model(
                **self.settings, save_callback=lambda info: saved.append(saved_checkpoint(info)),
                stop_callback=lambda: next(stops),
            )
        self.assertTrue(result["stopped"])
        interrupted = saved[-1]
        self.assertEqual(interrupted["best_val_loss"], 1.0)
        with patch.object(trainer, "VAL_EVERY_BATCHES", 1), \
             patch.object(trainer, "VAL_PATIENCE", 2), \
             patch.object(trainer, "evaluate", return_value=3.0):
            result = trainer.train_model(
                **self.settings, resume=interrupted,
                save_callback=lambda info: saved.append(saved_checkpoint(info)),
            )
        self.assertTrue(result["early_stopped"])
        final = saved[-1]
        self.assertEqual(final["best_val_loss"], 1.0)
        for key, tensor in interrupted["best_model_state"].items():
            self.assertTrue(torch.equal(tensor, final["model_state"][key]), key)
        for key, state in interrupted["best_optimizer_state"]["state"].items():
            for name, value in state.items():
                actual = final["optimizer_state"]["state"][key][name]
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(value, actual), name)

    def test_disabled_early_stopping_checkpoint_can_resume(self):
        saved = []
        settings = {**self.settings, "epochs": 1, "val_every_batches": 1}
        with patch.object(trainer, "evaluate", return_value=1.0):
            trainer.train_model(
                **settings, early_stopping=False, stop_callback=lambda: True,
                save_callback=lambda info: saved.append(saved_checkpoint(info)),
            )
            self.assertIsNone(saved[-1]["patience_reference"])
            saved[-1]["val_climb_count"] = None
            resumed = []
            trainer.train_model(
                **settings, early_stopping=False, resume=saved[-1],
                save_callback=lambda info: resumed.append(saved_checkpoint(info)),
            )

        self.assertTrue(resumed[-1]["finished"])

    def test_legacy_checkpoint_expands_vocabulary_and_optimizer(self):
        self.path.write_text("ab" * 100 + "z" * 20, encoding="utf-8")
        model = TinyGPT(2, d_model=4, num_heads=1, num_layers=1,
                        max_seq=3, dropout=0.0, dim_feedforward=8)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        F.cross_entropy(model(torch.tensor([[0, 1, 0]])), torch.tensor([1])).backward()
        optimizer.step()
        old = {
            "stoi": {"a": 0, "b": 1},
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "next_epoch": 0,
        }
        saved = []
        with patch.object(trainer, "evaluate", return_value=2.0):
            trainer.train_model(
                **self.settings, resume=old, stop_callback=lambda: True,
                save_callback=lambda info: saved.append(saved_checkpoint(info)),
            )
        checkpoint = saved[-1]
        self.assertEqual(checkpoint["stoi"], {"a": 0, "b": 1, "z": 2})
        self.assertEqual(checkpoint["model_state"]["head.weight"].shape[0], 3)
        self.assertEqual(checkpoint["optimizer_state"]["param_groups"][0]["lr"], 0.001)
        self.assertEqual(checkpoint["best_val_loss"], 2.0)

    def test_epoch_end_does_not_repeat_validation(self):
        self.path.write_text("ab" * 10, encoding="utf-8")
        settings = {**self.settings, "seq_len": 1, "batch_size": 9, "epochs": 1}
        saved = []
        with patch.object(trainer, "VAL_EVERY_BATCHES", 2), \
             patch.object(trainer, "evaluate", side_effect=[3.0, 2.0]) as evaluate:
            trainer.train_model(**settings, save_callback=lambda info: saved.append(saved_checkpoint(info)))
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(saved[-1]["best_val_loss"], 2.0)
        self.assertTrue(saved[-1]["finished"])

    def test_epoch_limit_restores_earlier_best(self):
        self.path.write_text("ab" * 10, encoding="utf-8")
        settings = {**self.settings, "seq_len": 1, "batch_size": 9, "epochs": 1}
        saved = []
        with patch.object(trainer, "VAL_EVERY_BATCHES", 1), \
             patch.object(trainer, "evaluate", side_effect=[3.0, 1.0, 2.0]):
            trainer.train_model(**settings, save_callback=lambda info: saved.append(saved_checkpoint(info)))
        self.assertEqual(saved[-1]["best_val_loss"], 1.0)
        for key, tensor in saved[-1]["best_model_state"].items():
            self.assertTrue(torch.equal(tensor, saved[-1]["model_state"][key]), key)


if __name__ == "__main__":
    unittest.main()

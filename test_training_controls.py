"""Check that desktop and web training controls keep the right settings."""

import unittest
from unittest.mock import patch

import web_page
import tiny_gpt_trainer
from tiny_gpt_trainer import TinyGPTTrainer, _status_message_tone


class FakeListbox:
    def __init__(self, items, selected):
        self.items = list(items)
        self.selected = tuple(selected)

    def curselection(self):
        return self.selected

    def get(self, index):
        return self.items[index]

    def delete(self, index):
        del self.items[index]


class TrainingControlTests(unittest.TestCase):
    def test_tkinter_can_unselect_multiple_files(self):
        app = TinyGPTTrainer.__new__(TinyGPTTrainer)
        app.training_files = ["/texts/one.txt", "/texts/two.txt", "/texts/three.txt"]
        app.file_listbox = FakeListbox(app.training_files, selected=(0, 2))

        app.unselect_files()

        self.assertEqual(app.training_files, ["/texts/two.txt"])
        self.assertEqual(app.file_listbox.items, ["/texts/two.txt"])

    def test_start_over_confirms_any_existing_checkpoint(self):
        app = TinyGPTTrainer.__new__(TinyGPTTrainer)
        app.root = object()
        app._note_setup = lambda _text: None
        picture = {
            "has_checkpoint": True,
            "phase": "training",
            "epoch": 1,
            "total_epochs": 10,
            "params": {},
        }

        with patch.object(
            tiny_gpt_trainer.messagebox, "askyesno", return_value=True
        ) as confirm:
            result = app._confirm_new_training(picture, {}, fresh=True)

        self.assertEqual(result, (True, ""))
        self.assertIs(confirm.call_args.kwargs["parent"], app.root)

    def test_start_page_offers_continue_and_start_over_confirmation_is_sent(self):
        page = web_page.page_html("start")

        self.assertIn('id="start-over"', page)
        self.assertIn('id="continue"', page)
        self.assertIn(
            "if (fresh && picture.has_checkpoint) {\n"
            "    confirmReplace = true;",
            page,
        )

    def test_start_page_renders_disabled_early_stopping_as_zero(self):
        page = web_page.page_html("start", {"params": {"early_stopping": False}})

        self.assertIn('id="param-early_stopping" type="number" value="0"', page)

    def test_system_messages_use_severity_colors_in_both_uis(self):
        self.assertEqual(_status_message_tone({"phase": "error"}), "critical")
        self.assertEqual(_status_message_tone({"phase": "paused"}), "warning")
        self.assertEqual(
            _status_message_tone({"phase": "training", "running": True}),
            "progress",
        )
        self.assertEqual(_status_message_tone({"phase": "idle"}), "idle")
        self.assertEqual(
            _status_message_tone(
                {"phase": "training", "message": "Stopping and saving..."}
            ),
            "warning",
        )

        page = web_page.page_html("progress")
        self.assertIn("#message.message-critical { color: #c62828; }", page)
        self.assertIn("#message.message-warning { color: #9a7400; }", page)
        self.assertIn("#message.message-progress { color: #2e7d32; }", page)
        self.assertIn("#message.message-idle { color: #1565c0; }", page)
        self.assertIn('status.phase === "error"', page)
        self.assertIn('status.phase === "paused"', page)


if __name__ == "__main__":
    unittest.main()

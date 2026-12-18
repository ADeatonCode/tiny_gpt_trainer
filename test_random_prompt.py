"""Check that random prompts come from training text and errors are reported."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import server


class RandomPromptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "text.txt"
        self.path.write_text("alpha beta gamma delta " * 20 + "VALIDATION" * 5, encoding="utf-8")
        self.service = server.TrainerService.__new__(server.TrainerService)
        self.service.lock = threading.Lock()
        self.service.files = [str(self.path)]
        self.service.params = {"seq_len": 32}
        self.service.status = {"phase": "idle", "running": False}

    def test_selects_bounded_phrase_from_training_portion(self):
        with patch("server.random.randrange", return_value=0):
            phrase = self.service.random_prompt()["prompt"]
        text = self.path.read_text(encoding="utf-8")
        train = text[:len(text) - len(text) // 10]
        self.assertIn(phrase, train)
        self.assertTrue(phrase.startswith("alpha beta"))
        self.assertLessEqual(len(phrase), 32)
        self.assertNotIn("\n", phrase)

    def test_missing_or_wordless_text_returns_error(self):
        self.service.files = []
        with self.assertRaisesRegex(RuntimeError, "Select training text"):
            self.service.random_prompt()
        self.service.files = [str(self.path)]
        self.path.write_text(" " * 1000, encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "no words"):
            self.service.random_prompt()

    def test_http_endpoint_returns_prompt_and_reports_errors(self):
        httpd = server.ReuseServer(("127.0.0.1", 0), server.Handler)
        self.addCleanup(httpd.server_close)
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_port}/random-prompt"
        with patch.object(server, "SERVICE", self.service):
            request = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=5) as response:
                body = json.load(response)
            self.assertIn(body["prompt"], self.path.read_text(encoding="utf-8"))
            self.service.files = []
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(error.exception.code, 400)
            self.assertIn("Select training text", json.load(error.exception)["error"])


if __name__ == "__main__":
    unittest.main()

"""Check that help pages are safe and missing guides show a clear error."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import server
import web_page


class HelpPageTests(unittest.TestCase):
    def test_help_navigation_and_safe_formatted_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "HELP.md"
            path.write_text(
                "# Guide\n\n**Read this**\n\n| Setting | Value |\n| --- | --- |\n"
                "| Width | 128 |\n\n<script>alert(1)</script>",
                encoding="utf-8",
            )
            with patch.object(web_page, "HELP_PATH", path):
                page = web_page.page_html("help")
        self.assertIn('class="here help-link" href="/help">Help</a>', page)
        self.assertIn("nav a.help-link { margin-left: auto; }", page)
        self.assertIn("<h1>Guide</h1>", page)
        self.assertIn("<strong>Read this</strong>", page)
        self.assertIn("<table>", page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn('href="/help">Help</a>', web_page.page_html("progress"))

    def test_help_route_and_missing_guide_error(self):
        class FakeService:
            def note_user_action(self):
                pass

            def snapshot(self):
                return {}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "HELP.md"
            path.write_text("# Test guide", encoding="utf-8")
            httpd = server.ReuseServer(("127.0.0.1", 0), server.Handler)
            thread = threading.Thread(target=httpd.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{httpd.server_port}/help"
                with patch.object(server, "SERVICE", FakeService()), \
                     patch.object(web_page, "HELP_PATH", path):
                    with urllib.request.urlopen(url, timeout=5) as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn("<h1>Test guide</h1>", response.read().decode())
                    path.unlink()
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        urllib.request.urlopen(url, timeout=5)
                    self.assertEqual(error.exception.code, 500)
                    self.assertIn("Could not open the help guide", json.load(error.exception)["error"])
            finally:
                httpd.shutdown()
                thread.join()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()

"""Download tests against a local server that misbehaves (no torch needed)."""

import http.server
import io
import os
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

import load_image_from_http_url as node  # noqa: E402


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.effect_noise((200, 300), 80).save(buffer, "PNG")
    return buffer.getvalue()


PNG = _png()


class _Handler(http.server.BaseHTTPRequestHandler):
    hits = {}
    release = threading.Event()  # keeps a silent connection open until the test ends

    def log_message(self, *args):
        pass

    def drip(self, data):
        """One byte at a time, each well inside the read timeout."""
        try:
            for byte in data:
                self.wfile.write(bytes([byte]))
                time.sleep(0.1)
        except OSError:
            pass

    def do_GET(self):
        self.hits[self.path] = attempt = self.hits.get(self.path, 0) + 1
        if self.path in ("/404", "/503"):
            self.send_error(int(self.path[1:]))
            return
        if self.path == "/slow-headers":
            self.drip(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
            return
        self.send_response(200)
        if self.path == "/repeated-length":
            self.send_header("Content-Length", str(len(PNG)))
        self.send_header("Content-Length", str(len(PNG)))
        self.end_headers()
        try:
            if self.path == "/stall" or (self.path == "/stall-once" and attempt == 1):
                self.wfile.write(PNG[:5000])
                self.wfile.flush()
                self.release.wait(10)
            elif self.path == "/truncated":
                self.wfile.write(PNG[:5000])
            elif self.path == "/trickle":
                self.drip(PNG[:50])
            else:
                self.wfile.write(PNG)
        except OSError:
            pass  # the client gave up, which is the point


class TestFetchImage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Handler.hits.clear()
        _Handler.release.clear()
        self.addCleanup(_Handler.release.set)
        patcher = mock.patch.multiple(
            node, READ_TIMEOUT_S=0.4, ATTEMPT_DEADLINE_S=0.8, RETRY_PAUSE_S=0.01
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def fetch(self, route):
        return node.fetch_image(f"http://127.0.0.1:{self.server.server_port}{route}")

    def assert_fails(self, route, attempts):
        started = time.monotonic()
        with self.assertRaises(RuntimeError) as caught:
            self.fetch(route)
        self.assertEqual(_Handler.hits[route], attempts)
        self.assertLess(time.monotonic() - started, 5)
        self.assertNotIn("127.0.0.1", str(caught.exception))
        return str(caught.exception)

    def test_returns_the_image_as_rgb(self):
        image = self.fetch("/ok")
        self.assertEqual((image.mode, image.size), ("RGB", (200, 300)))
        self.assertEqual(_Handler.hits["/ok"], 1)

    def test_recovers_when_the_first_connection_goes_silent(self):
        started = time.monotonic()
        self.assertEqual(self.fetch("/stall-once").size, (200, 300))
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(_Handler.hits["/stall-once"], 2)

    def test_gives_up_when_every_connection_goes_silent(self):
        self.assert_fails("/stall", attempts=3)

    def test_gives_up_when_the_download_only_trickles(self):
        self.assertIn("exceeded", self.assert_fails("/trickle", attempts=3))

    def test_gives_up_when_the_headers_only_trickle(self):
        self.assertIn("exceeded", self.assert_fails("/slow-headers", attempts=3))

    def test_accepts_a_repeated_content_length(self):
        self.assertEqual(self.fetch("/repeated-length").size, (200, 300))

    def test_rejects_a_truncated_download(self):
        self.assert_fails("/truncated", attempts=3)

    def test_retries_a_server_error(self):
        self.assertIn("HTTP 503", self.assert_fails("/503", attempts=3))

    def test_does_not_retry_a_missing_image(self):
        self.assertIn("HTTP 404", self.assert_fails("/404", attempts=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)

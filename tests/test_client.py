"""ChatClient against a local HTTP server, no network needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import pytest

from evals.extractors.llm import ChatClient


class _Handler(BaseHTTPRequestHandler):
    bodies: list = []
    reject_json_mode = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        if self.reject_json_mode and "response_format" in body:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "response_format not supported in thinking mode"}')
            return
        payload = {"choices": [{"message": {"role": "assistant", "content": "{}"}}],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        out = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.bodies = []
    _Handler.reject_json_mode = False
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield _Handler, f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_json_mode_is_dropped_after_a_400_and_the_request_retried(server):
    handler, url = server
    handler.reject_json_mode = True
    client = ChatClient(model="m", base_url=url, api_key="k")
    r = client.complete([{"role": "user", "content": "x"}], json_mode=True)
    assert r["message"]["content"] == "{}"
    assert "response_format" in handler.bodies[0]
    assert "response_format" not in handler.bodies[1]
    client.complete([{"role": "user", "content": "y"}], json_mode=True)
    assert "response_format" not in handler.bodies[2]  # remembered for the rest of the run


def test_reasoning_settings_are_passed_through(server, monkeypatch):
    handler, url = server
    monkeypatch.setenv("LLM_REASONING_EFFORT", "max")
    monkeypatch.setenv("LLM_THINKING", "enabled")
    client = ChatClient(model="m", base_url=url, api_key="k")
    client.complete([{"role": "user", "content": "x"}])
    assert handler.bodies[0]["reasoning_effort"] == "max"
    assert handler.bodies[0]["thinking"] == {"type": "enabled"}
    assert client.settings == "effort=max,thinking=enabled"


class _SlowOnceHandler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        import time
        type(self).calls += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        if type(self).calls == 1:
            time.sleep(2)  # longer than the client's timeout: a stalled request
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "{}"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            self.wfile.write(out)
        except BrokenPipeError:
            pass

    def log_message(self, *args):
        pass


def test_a_stalled_request_is_retried():
    _SlowOnceHandler.calls = 0
    # Threading server: the retry must not queue behind the stalled first request.
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowOnceHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = ChatClient(model="m", base_url=f"http://127.0.0.1:{srv.server_port}", api_key="k", timeout=1)
        r = client.complete([{"role": "user", "content": "x"}])
        assert r["message"]["content"] == "{}"
        assert _SlowOnceHandler.calls == 2
    finally:
        srv.shutdown()


def test_gives_up_after_the_retry_budget(monkeypatch):
    monkeypatch.setenv("LLM_RETRIES", "0")
    _SlowOnceHandler.calls = 0
    # Threading server: the retry must not queue behind the stalled first request.
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowOnceHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = ChatClient(model="m", base_url=f"http://127.0.0.1:{srv.server_port}", api_key="k", timeout=1)
        with pytest.raises(TimeoutError):
            client.complete([{"role": "user", "content": "x"}])
    finally:
        srv.shutdown()


class _DropOnceHandler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        type(self).calls += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        if type(self).calls == 1:
            self.connection.close()  # drop the connection without a response
            return
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "{}"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def test_a_dropped_connection_is_retried():
    _DropOnceHandler.calls = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _DropOnceHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = ChatClient(model="m", base_url=f"http://127.0.0.1:{srv.server_port}", api_key="k", timeout=5)
        assert client.complete([{"role": "user", "content": "x"}])["message"]["content"] == "{}"
        assert _DropOnceHandler.calls == 2
    finally:
        srv.shutdown()

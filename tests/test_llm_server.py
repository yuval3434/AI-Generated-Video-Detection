"""The language model server must never stay in memory. A small fake server is used instead of llama-server."""

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

import checks.llm_server as llm_server
from checks.llm_server import LocalServer, NotEnoughGpuMemory

ROOT = Path(__file__).resolve().parent.parent
FAKE = """
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *args): pass
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""
PARENT = """
import sys, time
from checks.llm_server import LocalServer
with LocalServer(sys.executable, "fake_llama", port=int(sys.argv[1])):
    print("ready", flush=True)
    time.sleep(60)
"""


@pytest.fixture
def port(tmp_path, monkeypatch):
    """A free port. LocalServer runs "exe -m model_file ...", so python -m fake_llama starts the fake server."""
    (tmp_path / "fake_llama.py").write_text(FAKE)
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{';' if sys.platform == 'win32' else ':'}{ROOT}")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def answers(port: int) -> bool:
    try:
        return requests.get(f"http://127.0.0.1:{port}/health", timeout=1).ok
    except requests.RequestException:
        return False


def stopped(port: int, seconds: float = 10) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if not answers(port):
            return True
        time.sleep(0.2)
    return False


def test_server_stops_after_use(port):
    with LocalServer(sys.executable, "fake_llama", port=port):
        assert answers(port)
    assert stopped(port)


def test_server_stops_after_an_error_in_the_middle(port):
    with pytest.raises(KeyboardInterrupt):
        with LocalServer(sys.executable, "fake_llama", port=port):
            raise KeyboardInterrupt
    assert stopped(port)


def test_server_stops_when_interrupted_while_starting(port, monkeypatch):
    server = LocalServer(sys.executable, "fake_llama", port=port)

    def interrupted():
        while not answers(port):
            time.sleep(0.1)
        raise KeyboardInterrupt

    monkeypatch.setattr(server, "wait_until_ready", interrupted)
    with pytest.raises(KeyboardInterrupt):
        server.__enter__()
    assert stopped(port)


def test_server_stops_when_the_program_is_killed(port):
    parent = subprocess.Popen([sys.executable, "-c", PARENT, str(port)], stdout=subprocess.PIPE, text=True, cwd=ROOT)
    assert parent.stdout.readline().strip() == "ready"
    assert answers(port)
    parent.kill()
    parent.wait()
    assert stopped(port)


def test_second_server_is_refused(port):
    with LocalServer(sys.executable, "fake_llama", port=port):
        with pytest.raises(RuntimeError, match="Another program"):
            LocalServer(sys.executable, "fake_llama", port=port).__enter__()


def test_program_that_does_not_start(port):
    with pytest.raises(RuntimeError, match="did not start") as error:
        LocalServer(sys.executable, "no_such_module", port=port).__enter__()
    assert "no_such_module" in str(error.value) and "Fatal Python error" not in str(error.value)


DEVICES = {
    "nvidia": "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3050 Laptop GPU (4095 MiB, 3299 MiB free)\n",
    "mac": "Available devices:\n  MTL0: Apple M2 (10922 MiB, 10922 MiB free)\n",
    "cpu only": "Available devices:\n",
}


@pytest.mark.parametrize("computer, cpu, fixed", [("nvidia", False, True), ("nvidia", True, False), ("mac", False, False), ("cpu only", False, False)])
def test_all_layers_are_fixed_only_with_nvidia(monkeypatch, computer, cpu, fixed):
    monkeypatch.setattr(llm_server.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, DEVICES[computer], ""))
    command = " ".join(LocalServer("llama-server", "model", cpu=cpu).command)
    assert ("--fit off -ngl 99" in command) == fixed
    assert ("--fit on" in command) == (not fixed)
    assert ("--device none -ngl 0" in command) == cpu


def test_missing_program_is_not_nvidia():
    assert not llm_server.uses_nvidia("no/such/program")


@pytest.mark.parametrize("line", ["E alloc_tensor_range: failed to allocate CUDA0 buffer of size 2729972736",
                                  "E llama_model_load: error loading model: unable to allocate CUDA0 buffer",
                                  "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 2603.50 MiB on device 0: cudaMalloc failed: out of memory"])
def test_not_enough_gpu_memory(port, tmp_path, line):
    (tmp_path / "no_memory.py").write_text(f"print({line!r}); raise SystemExit(1)")
    with pytest.raises(NotEnoughGpuMemory):
        LocalServer(sys.executable, "no_memory", port=port).__enter__()


def test_layers_are_read_from_the_log(port, tmp_path):
    (tmp_path / "with_layers.py").write_text("print('load_tensors: offloaded 33/33 layers to GPU', flush=True)\nimport fake_llama\n")
    with LocalServer(sys.executable, "with_layers", port=port) as server:
        assert server.layers() == "33/33"

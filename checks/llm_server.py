"""Start and stop a local llama.cpp server for checks/llm_check.py.

A 4 GB GPU has no room for the face model and the language model together. Release the face model first:

    del detector            # drop every reference to it (in Streamlit: load_detector.clear())
    release_gpu()
    with LocalServer(exe, model_file) as server:
        LLMCheck(server=server.url).check(sentences)
"""

import gc
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

WATCHDOG = Path(__file__).with_name("llm_watchdog.py")
CONTEXT = 4096  # tokens. A 60-second transcript, the prompt and the answer need less than 2500
FREE_MARGIN = 200  # MiB of GPU memory to leave free


def release_gpu() -> None:
    """Give the memory of deleted PyTorch models back to the GPU."""
    gc.collect()
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
        sys.modules["torch"].cuda.empty_cache()


class LocalServer:
    """llama-server puts as many layers on the GPU as fit in the free memory, and runs the rest on the CPU (--fit)."""

    def __init__(self, exe: str, model_file: str, cpu: bool = False, port: int = 8080, context: int = CONTEXT):
        self.url = f"http://127.0.0.1:{port}/v1"
        self.health = f"http://127.0.0.1:{port}/health"
        self.command = [str(exe), "-m", str(model_file), "--host", "127.0.0.1", "--port", str(port), "-c", str(context),
                        "-np", "1", "--cache-ram", "0", "--fit", "on", "--fit-target", str(FREE_MARGIN)]
        if cpu:
            self.command += ["--device", "none", "-ngl", "0"]
        self.process = self.log = None

    def __enter__(self):
        try:
            requests.get(self.health, timeout=2)
        except requests.RequestException:
            pass
        else:
            raise RuntimeError(f"Another program already answers at {self.health}. Stop it or use another port.")
        self.log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        # Through the watchdog, so llama-server also stops if this program is killed
        self.process = subprocess.Popen([sys.executable, str(WATCHDOG), *self.command], stdin=subprocess.PIPE,
                                        stdout=self.log, stderr=subprocess.STDOUT)
        try:
            if self.wait_until_ready():
                return self
            text = self.read_log()
        except BaseException:
            self.__exit__()
            raise
        self.__exit__()
        raise RuntimeError("llama-server did not start:\n" + text[-1500:])

    def wait_until_ready(self) -> bool:
        deadline = time.time() + 180
        while time.time() < deadline and self.process.poll() is None:
            try:
                if requests.get(self.health, timeout=2).ok:
                    return True
            except requests.RequestException:
                pass
            time.sleep(0.3)
        return False

    def read_log(self) -> str:
        self.log.seek(0)
        return self.log.read()

    def __exit__(self, *_):
        self.process.stdin.close()  # tells the watchdog to stop llama-server
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.log.close()

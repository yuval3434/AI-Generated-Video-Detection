"""Run a command, and stop it when this program's standard input closes.

checks/llm_server.py starts llama-server through this file. The pipe closes when the parent stops the server, and also when the
parent is killed, so no llama-server stays in memory. Windows and macOS do not stop child programs by themselves.
"""

import signal
import subprocess
import sys
import threading


def main() -> int:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C: wait for the pipe to close
    process = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL)

    def stop_with_parent():
        sys.stdin.buffer.read()  # returns when the pipe closes
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()

    threading.Thread(target=stop_with_parent, daemon=True).start()
    return process.wait()


if __name__ == "__main__":
    sys.exit(main())

"""Four-core QEMU virt integration test for the documented Unsloth model."""
import os
import re
import select
import subprocess
import sys
import time
from contextlib import contextmanager


@contextmanager
def boot(command):
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        yield proc
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def until(proc, marker, timeout=180):
    deadline = time.monotonic() + timeout
    data = bytearray()
    while marker not in data:
        wait = deadline - time.monotonic()
        if wait <= 0 or not select.select([proc.stdout], [], [], wait)[0]:
            raise TimeoutError(f"Waiting for {marker!r} after {data!r}")
        part = os.read(proc.stdout.fileno(), 4096)
        if not part:
            raise RuntimeError(f"QEMU exited after {data!r}")
        data.extend(part)
        sys.stdout.buffer.write(part)
        sys.stdout.buffer.flush()
    return bytes(data)


def turn(proc, message, expected):
    proc.stdin.write(message.encode() + b"\r\n")
    proc.stdin.flush()
    out = until(proc, b"You> ")
    if message == "/reset":
        assert expected in out and b"t/s" not in out
        return
    _, marker, reply = out.partition(b"Qwen> ")
    text, sep, stats = reply.rpartition(b" (p ")
    if not marker or not sep or expected not in text:
        raise AssertionError(f"Expected {expected!r} in {reply!r}")
    match = re.fullmatch(rb"(\d+\.\d{2})t/s, d (\d+\.\d{2})t/s t (\d+\.\d{2})t/s\)\s+You> ", stats)
    assert match, stats
    p, d, t = map(float, match.groups())
    assert 0 < min(p, d) <= t <= max(p, d), stats


command = sys.argv[1:]
# Omit the loader to exercise the CRC error path.
with boot(command[:command.index("-device")]) as proc:
    until(proc, b"Model CRC mismatch", 30)
with boot(command) as proc:
    if b"4 cores online" not in until(proc, b"You> ", 30):
        raise AssertionError("Missing SMP banner")
    turn(proc, "2+2=?", b"4")
    turn(proc, "그 답에 1을 더해. 숫자만 답해.", b"5")
    turn(proc, "/reset", b"History cleared")
print("PASS")

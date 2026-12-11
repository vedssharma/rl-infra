"""Counter-based random streams.

Each draw is a pure function of (world seed, stream name, counter). So the world only has to
store a small dict of counters to be reproducible and forkable, and draws in one stream never
shift the values another stream sees. Adding a log line, for example, cannot change a later
load-test result.
"""

from __future__ import annotations

import hashlib

_MANTISSA = float(1 << 53)


def _digest(seed: int, stream: str, counter: int, size: int) -> bytes:
    return hashlib.blake2b(f"{seed}\x1f{stream}\x1f{counter}".encode(), digest_size=size).digest()


def unit(seed: int, stream: str, counter: int) -> float:
    """A float in [0, 1)."""
    return (int.from_bytes(_digest(seed, stream, counter, 8), "big") >> 11) / _MANTISSA


def token(seed: int, stream: str, counter: int, length: int = 8) -> str:
    """A lowercase hex string, for resource ids and names."""
    return _digest(seed, stream, counter, (length + 1) // 2).hex()[:length]

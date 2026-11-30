"""Shared, keep-alive httpx clients (one TLS handshake per host instead of one per call: saves 100-300 ms per
STT/TTS/LLM request). httpx.Client is thread-safe, so the worker threads share these."""

import threading
from typing import Dict

import httpx

_clients: Dict[str, httpx.Client] = {}
_lock = threading.Lock()


def get(name: str = "default") -> httpx.Client:
    c = _clients.get(name)
    if c is None or c.is_closed:
        with _lock:
            c = _clients.get(name)
            if c is None or c.is_closed:
                c = httpx.Client(timeout=15.0, limits=httpx.Limits(max_keepalive_connections=8,
                                                                    keepalive_expiry=60.0))
                _clients[name] = c
    return c


def close_all() -> None:
    with _lock:
        for c in _clients.values():
            try:
                c.close()
            except Exception:
                pass
        _clients.clear()

"""Python ctypes bridge to the C++20 lock-free SPSC ring buffer (with fallback)."""

from __future__ import annotations

import ctypes
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .timing import now_ns

_DEFAULT_LIB_PATH = Path(__file__).resolve().parents[2] / "build" / "libring_buffer_c.so"


@dataclass(slots=True)
class PoppedSlot:
    seq: int
    feed_ts_ns: int
    ingest_ts_ns: int
    pop_ts_ns: int
    event_idx: int
    headline: str


class LockFreeRingBuffer:
    """Wraps libring_buffer_c.so when built, falling back to deque for portability."""

    def __init__(self, capacity_pow2: int = 4096, lib_path: Path | None = None) -> None:
        path = lib_path or _DEFAULT_LIB_PATH
        self._lib = None
        self._handle = None
        self._fallback: deque[tuple[int, int, int, int, str]] | None = None

        if path.exists():
            lib = ctypes.CDLL(str(path))
            lib.rb_create.argtypes = [ctypes.c_size_t]
            lib.rb_create.restype = ctypes.c_void_p
            lib.rb_destroy.argtypes = [ctypes.c_void_p]
            lib.rb_destroy.restype = None
            lib.rb_push.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_int64,
                ctypes.c_uint32,
                ctypes.c_char_p,
            ]
            lib.rb_push.restype = ctypes.c_int
            lib.rb_pop.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            lib.rb_pop.restype = ctypes.c_int

            self._lib = lib
            self._handle = lib.rb_create(capacity_pow2)
            self._buf = ctypes.create_string_buffer(256)
            self._seq = ctypes.c_uint64()
            self._feed_ts = ctypes.c_int64()
            self._ingest_ts = ctypes.c_int64()
            self._pop_ts = ctypes.c_int64()
            self._ev_idx = ctypes.c_uint32()
        else:
            self._fallback = deque(maxlen=capacity_pow2)

    @property
    def is_cpp_backed(self) -> bool:
        return self._lib is not None and self._handle is not None

    def push(self, seq: int, feed_ts_ns: int, event_idx: int, headline: str) -> bool:
        if self._lib is not None and self._handle is not None:
            res = self._lib.rb_push(
                self._handle,
                seq,
                feed_ts_ns,
                event_idx,
                headline.encode("utf-8", errors="replace"),
            )
            return res == 1
        assert self._fallback is not None
        if len(self._fallback) == self._fallback.maxlen:
            return False
        self._fallback.append((seq, feed_ts_ns, now_ns(), event_idx, headline))
        return True

    def pop(self) -> PoppedSlot | None:
        if self._lib is not None and self._handle is not None:
            res = self._lib.rb_pop(
                self._handle,
                ctypes.byref(self._seq),
                ctypes.byref(self._feed_ts),
                ctypes.byref(self._ingest_ts),
                ctypes.byref(self._pop_ts),
                ctypes.byref(self._ev_idx),
                self._buf,
                256,
            )
            if res != 1:
                return None
            return PoppedSlot(
                seq=self._seq.value,
                feed_ts_ns=self._feed_ts.value,
                ingest_ts_ns=self._ingest_ts.value,
                pop_ts_ns=self._pop_ts.value,
                event_idx=self._ev_idx.value,
                headline=self._buf.value.decode("utf-8", errors="replace"),
            )
        assert self._fallback is not None
        if not self._fallback:
            return None
        seq, feed_ts, ingest_ts, ev_idx, headline = self._fallback.popleft()
        return PoppedSlot(seq, feed_ts, ingest_ts, now_ns(), ev_idx, headline)

    def close(self) -> None:
        if self._lib is not None and self._handle is not None:
            self._lib.rb_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

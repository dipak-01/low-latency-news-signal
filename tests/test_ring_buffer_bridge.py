"""Tests for C++ SPSC ring buffer Python ctypes bridge."""

from news_signal.ring_buffer import LockFreeRingBuffer


def test_cpp_ring_buffer_bridge() -> None:
    rb = LockFreeRingBuffer(capacity_pow2=64)
    assert rb.is_cpp_backed, "Expected libring_buffer_c.so to be built"

    assert rb.push(1, 100_000, 0, "NVDA reports Q4 EPS beat")
    assert rb.push(2, 200_000, 1, "AAPL cuts guidance")

    s1 = rb.pop()
    assert s1 is not None
    assert s1.seq == 1
    assert s1.headline == "NVDA reports Q4 EPS beat"
    assert s1.pop_ts_ns >= s1.ingest_ts_ns

    s2 = rb.pop()
    assert s2 is not None
    assert s2.seq == 2
    assert rb.pop() is None
    rb.close()

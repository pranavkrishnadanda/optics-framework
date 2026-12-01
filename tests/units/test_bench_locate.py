"""The locate-time benchmark records every strategy call and summarises it honestly."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

import optics_framework.common.strategies as strategies

pytestmark = pytest.mark.white_box

_spec = importlib.util.spec_from_file_location("bench_locate", Path(__file__).parents[2] / "tools" / "bench_locate.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


@pytest.fixture
def clock(monkeypatch):
    state = SimpleNamespace(now=100.0)
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: state.now))
    return state


def _strategy(clock, result):
    class Fake:
        def locate(self, element, index=0):
            clock.now += 0.05
            if isinstance(result, Exception):
                raise result
            return result
    return Fake()


def test_record_times_hit_miss_and_error(clock):
    samples = []
    with bench.record(samples, "dom_text", 0):
        strategies._run_locate(_strategy(clock, (1, 2)), "x", 0, None)
        strategies._run_locate(_strategy(clock, None), "x", 0, None)
        failing = _strategy(clock, ValueError("boom"))
        with pytest.raises(ValueError, match="boom"):
            strategies._run_locate(failing, "x", 0, None)

    assert [s.outcome for s in samples] == ["hit", "miss", "error"]
    assert all(s.seconds == pytest.approx(0.05) for s in samples)
    assert {(s.kind, s.repeat, s.strategy) for s in samples} == {("dom_text", 0, "Fake")}


def test_record_restores_original():
    original = strategies._run_locate
    recording = bench.record([], "xpath", 0)
    with pytest.raises(RuntimeError, match="run failed"), recording:
        raise RuntimeError("run failed")
    assert strategies._run_locate is original


def test_summarize_percentiles_small_n():
    samples = [bench.Sample("pixel_text", r, "TextDetectionStrategy", "hit", s) for r, s in enumerate([1.0, 2.0, 3.0])]

    rows = bench.summarize(samples)

    ocr = next(r for r in rows if r.strategy == "TextDetectionStrategy")
    assert (ocr.n, ocr.hits, ocr.p50, ocr.p95, ocr.spread) == (3, 3, 2.0, 3.0, 1.0)
    assert rows[-1].strategy == "TOTAL"
    assert rows[-1].p50 == 2.0


def test_summarize_total_sums_each_repeat():
    samples = [
        bench.Sample("pixel_text", 0, "TextElementStrategy", "miss", 3.0),
        bench.Sample("pixel_text", 0, "TextDetectionStrategy", "hit", 1.0),
        bench.Sample("pixel_text", 1, "TextElementStrategy", "miss", 3.0),
        bench.Sample("pixel_text", 1, "TextDetectionStrategy", "hit", 2.0),
    ]

    total = next(r for r in bench.summarize(samples) if r.strategy == "TOTAL")

    assert (total.n, total.p50, total.p95) == (2, 4.0, 5.0)

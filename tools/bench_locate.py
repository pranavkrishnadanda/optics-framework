"""Locate-time baseline for issue #843: how long each strategy takes, per locator kind.

Times every strategy call by wrapping ``strategies._run_locate`` for the length of a run,
so no product code changes.
"""
from __future__ import annotations

import argparse
import math
import platform
import resource
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal, NamedTuple

from optics_framework.api.action_keyword import ActionKeyword
from optics_framework.common import strategies
from optics_framework.helper.execute import run_project

PAGE = Path(__file__).resolve().parents[1] / "tests" / "integration" / "web_fixture" / "bench.html"
ICON = "bench_icon.png"
STEP = "STEP"
KINDS = {
    "xpath": "//button[@id='pay']",
    "dom_text": "Pay now",
    "pixel_text": "Canvas Total",
    "image": ICON,
    "pixel_text_busy": "Canvas Total",  # same text on a page with a spinner, so no two frames are equal
}
CONFIG = """\
driver_sources:
  - playwright:
      enabled: true
      capabilities:
        headless: true
        element_timeout_ms: {timeout_ms}
elements_sources:
  - playwright_find_element:
      enabled: true
  - playwright_page_source:
      enabled: true
  - playwright_screenshot:
      enabled: true
text_detection:
  - rapidocr:
      enabled: true
image_detection:
  - templatematch:
      enabled: true
save_captures: {captures}
"""


class Sample(NamedTuple):
    kind: str
    repeat: int
    strategy: str
    outcome: Literal["hit", "miss", "error"]
    seconds: float


class Row(NamedTuple):
    kind: str
    strategy: str
    n: int
    hits: int
    p50: float
    p95: float
    spread: float


def _label(strategy) -> str:
    # One strategy class runs once per element source, so the source keeps their rows apart.
    source = getattr(strategy, "element_source", None)
    name = type(strategy).__name__
    return f"{name}({type(source).__name__})" if source is not None else name


@contextmanager
def record(samples: list[Sample], kind: str, repeat: int) -> Iterator[None]:
    """Time each strategy call and each whole step (locate + act). Step N's samples are labelled ``kind#N``,
    so the first step, which also loads the OCR model, stays apart from the warm ones."""
    original_locate = strategies._run_locate
    original_step = ActionKeyword._locate_and_act
    step = 0

    def label() -> str:
        return f"{kind}#{step}" if step else kind

    def timed_locate(strategy, element, index, aoi):
        start = time.perf_counter()
        outcome = "error"
        try:
            result = original_locate(strategy, element, index, aoi)
            outcome = "miss" if result is None else "hit"
            return result
        finally:
            samples.append(Sample(label(), repeat, _label(strategy), outcome, time.perf_counter() - start))

    def timed_step(self, *args, **kwargs):
        nonlocal step
        step += 1
        start = time.perf_counter()
        outcome = "error"
        try:
            result = original_step(self, *args, **kwargs)
            outcome = "hit"
            return result
        finally:
            samples.append(Sample(label(), repeat, STEP, outcome, time.perf_counter() - start))

    strategies._run_locate = timed_locate
    ActionKeyword._locate_and_act = timed_step
    try:
        yield
    finally:
        strategies._run_locate = original_locate
        ActionKeyword._locate_and_act = original_step


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)), 1) - 1]


def _row(kind: str, strategy: str, values: list[float], hits: int) -> Row:
    p50 = _percentile(values, 50)
    spread = (max(values) - min(values)) / p50 if p50 else 0.0
    return Row(kind, strategy, len(values), hits, p50, _percentile(values, 95), spread)


def summarize(samples: list[Sample]) -> list[Row]:
    by_strategy: dict[tuple[str, str], list[Sample]] = defaultdict(list)
    totals: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for s in samples:
        by_strategy[(s.kind, s.strategy)].append(s)
        if s.strategy != STEP:
            totals[s.kind][s.repeat] += s.seconds
    rows = []
    for kind in sorted({s.kind for s in samples}):
        for (k, strategy), group in sorted(by_strategy.items()):
            if k == kind:
                rows.append(_row(kind, strategy, [s.seconds for s in group], sum(s.outcome == "hit" for s in group)))
        if kind in totals:
            rows.append(_row(kind, "TOTAL", list(totals[kind].values()), 0))
    return rows


def make_icon(path: Path) -> None:
    """Crop the page's icon from a real screenshot, so templatematch sees the same pixels."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(PAGE.as_uri())
        page.locator("#icon").screenshot(path=str(path))
        browser.close()


def build_project(tmp: Path, kind: str, timeout_ms: int, captures: bool) -> Path:
    project = tmp / kind
    url = PAGE.as_uri() + ("?busy" if kind.endswith("_busy") else "")
    files = {
        "config.yaml": CONFIG.format(timeout_ms=timeout_ms, captures=str(captures).lower()),
        "test_cases/test_cases.csv": "test_case,test_step\nSuite Setup,Open Page\nLocate,Journey\nSuite Teardown,Close Page\n",
        "modules/modules.csv": (
            "module_name,module_step,param_1,param_2\n"
            f"Open Page,Launch App,{url}\n"
            f"Journey,Press Element,{KINDS[kind]}\n"
            f"Journey,Press Element,{KINDS[kind]}\n"
            "Close Page,Close And Terminate App\n"
        ),
        "test_data/elements.csv": "Element_Name,Element_ID\npay_button,//button[@id='pay']\n",
    }
    for name, content in files.items():
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return project


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _table(rows: list[Row], cpu: dict[str, list[float]]) -> str:
    lines = [
        "| kind#step | strategy | n | hits | p50 s | p95 s | spread |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.kind} | {r.strategy} | {r.n} | {r.hits} | {r.p50:.3f} | {r.p95:.3f} | {r.spread:.0%} |"
        )
    per_run = ", ".join(f"{kind} {_percentile(values, 50):.2f} s" for kind, values in cpu.items())
    lines.append(f"\nPython-process CPU per run, p50 (whole session incl. OCR model load; excludes Chromium): {per_run}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout-ms", type=int, default=10000)
    parser.add_argument("--no-captures", action="store_true")
    parser.add_argument("--kinds", nargs="+", choices=list(KINDS), default=list(KINDS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=None, help="where the throwaway projects go")
    args = parser.parse_args(argv)
    work = args.work or Path(tempfile.mkdtemp(prefix="bench_locate_"))
    captures = not args.no_captures

    samples: list[Sample] = []
    cpu: dict[str, list[float]] = defaultdict(list)
    for kind in args.kinds:
        project = build_project(work, kind, args.timeout_ms, captures)
        if kind == "image":
            make_icon(project / ICON)
        for repeat in range(args.repeats):
            before = _cpu_seconds()
            with record(samples, kind, repeat):
                passed = run_project(str(project), use_printer=False)
            if not passed:
                print(f"{kind}: run {repeat} failed; see {project}", file=sys.stderr)
                return 1
            if not any(s.repeat == repeat and s.kind.startswith(f"{kind}#") for s in samples):
                print(f"{kind}: run {repeat} passed but timed no step; see {project}", file=sys.stderr)
                return 1
            cpu[kind].append(_cpu_seconds() - before)

    # ru_maxrss is bytes on macOS and KiB on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    header = (
        f"timeout {args.timeout_ms} ms · captures {'on' if captures else 'off'} · OCR rapidocr · image templatematch · "
        f"{args.repeats} repeats · 2 identical steps per run (#1 cold, #2 warm) · peak RSS {peak / 2**20:.0f} MiB (Python process, all runs) · Python {platform.python_version()} · {platform.platform()}"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        f.write(f"\n### {header}\n\n{_table(summarize(samples), cpu)}\n")
    print(args.out.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

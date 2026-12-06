import asyncio
import json
import sys
import types

import pytest

from optics_framework.engines.drivers.electron_app import ElectronApp


class _FakeInspector:
    def __init__(self, replies: list[dict]) -> None:
        self.replies = replies
        self.sent: list[dict] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def recv(self) -> str:
        return json.dumps({"id": 1, "result": self.replies.pop(0)})


def _with_fake_websocket(monkeypatch: pytest.MonkeyPatch, inspector: _FakeInspector) -> None:
    client = types.ModuleType("websockets.asyncio.client")
    client.connect = lambda *_args, **_kwargs: inspector
    package = types.ModuleType("websockets")
    asyncio_package = types.ModuleType("websockets.asyncio")
    monkeypatch.setitem(sys.modules, "websockets", package)
    monkeypatch.setitem(sys.modules, "websockets.asyncio", asyncio_package)
    monkeypatch.setitem(sys.modules, "websockets.asyncio.client", client)


@pytest.mark.parametrize(
    ("script", "compile_result", "expect_body"),
    [
        ("({ theme: 'dark', nested: { ok: true } })", {}, False),
        ("if (electron.app) { return { name: electron.app.getName() }; }", {"exceptionDetails": {"text": "not an expression"}}, True),
    ],
)
def test_main_process_script_can_contain_javascript_braces(
    monkeypatch: pytest.MonkeyPatch, script: str, compile_result: dict, expect_body: bool
):
    inspector = _FakeInspector([{}, compile_result, {"result": {"value": "ok"}}])
    _with_fake_websocket(monkeypatch, inspector)
    app = object.__new__(ElectronApp)
    app._find_inspector = lambda: "ws://main"

    assert asyncio.run(app.evaluate(script)) == "ok"

    evaluate = [sent for sent in inspector.sent if sent["method"] == "Runtime.evaluate"][0]
    wrapped = evaluate["params"]["expression"]
    assert script in wrapped
    assert ("return (\n" not in wrapped) is expect_body

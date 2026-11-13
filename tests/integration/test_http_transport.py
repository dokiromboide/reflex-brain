"""The optional streamable-HTTP transport serves the same tool catalog as stdio."""
import json
import os
import socket
import subprocess
import sys
import time

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def http_server(tmp_path):
    port = _free_port()
    env = {**os.environ, "REFLEX_DATA_DIR": str(tmp_path), "REFLEX_WARMUP_MODEL": "0",
           "REFLEX_SCHEDULER_ENABLED": "0", "REFLEX_MCP_AUTH_TOKEN": "secret-token"}
    env.pop("REFLEX_DB_PATH", None)
    env.pop("REFLEX_FAISS_PATH", None)
    proc = subprocess.Popen([sys.executable, "-m", "continual_brain.mcp.server", "--transport",
                             "streamable-http", "--port", str(port)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 120
    while time.time() < deadline:
        try:
            if httpx.get(base + "/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("HTTP server did not start")
    yield base
    proc.kill()
    proc.wait()


async def test_http_catalog_status_and_auth(http_server):
    headers = {"Authorization": "Bearer secret-token"}
    async with streamablehttp_client(http_server + "/mcp", headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            assert len(tools) >= 22
            assert {"reflex_query", "reflex_remember", "reflex_status"} <= {t.name for t in tools}
            status = json.loads((await session.call_tool("reflex_status", {})).content[0].text)
            assert status["warmup"]["state"] in ("running", "ready")
            result = await session.call_tool("reflex_query", {"query": "anything", "expand_depth": 1})
            assert not result.isError
    unauthorized = httpx.post(http_server + "/mcp", json={}, headers={"Accept": "application/json, text/event-stream"})
    assert unauthorized.status_code == 401
    rebinding = httpx.post(http_server + "/mcp", json={}, headers={**headers, "Host": "evil.example"})
    assert rebinding.status_code in (400, 403, 421)

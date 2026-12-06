"""Integration test: needs Node.js, network and Playwright MCP. Skipped if npx is missing."""
import asyncio
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.mcp_client import MCPBrowser

pytestmark = pytest.mark.skipif(shutil.which("npx") is None and shutil.which("npx.cmd") is None,
                                reason="Node.js/npx not installed")


def test_connect_and_discover_tools():
    async def go():
        b = MCPBrowser()
        await b.start()
        try:
            names = {t.name for t in b.tools}
            assert names, "no tools discovered"
            print(sorted(names))
        finally:
            await b.close()
    asyncio.run(go())

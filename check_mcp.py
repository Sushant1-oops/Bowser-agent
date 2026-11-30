"""Phase 1 check: start Playwright MCP, list tools, open a page, print a snapshot."""
import asyncio

from app.mcp_client import MCPBrowser


async def main():
    b = MCPBrowser()
    await b.start()
    try:
        print("Tools:", ", ".join(t.name for t in b.tools))
        text, _, err = await b.call("browser_navigate", {"url": "https://example.com"})
        print("navigate error:", err)
        text, _, err = await b.call("browser_snapshot", {})
        print(text[:800])
    finally:
        await b.close()


asyncio.run(main())

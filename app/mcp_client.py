import asyncio
import logging
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from . import config

log = logging.getLogger("webpilot.mcp")


class MCPBrowser:
    """Persistent stdio connection to the Playwright MCP server."""

    def __init__(self):
        self.session = None
        self.tools = []
        self._stack = None

    async def start(self):
        args = [config.MCP_PACKAGE]
        if config.MCP_BROWSER:
            args += ["--browser", config.MCP_BROWSER]
        if config.HEADLESS:
            args.append("--headless")
        # heavy/animated sites (BookMyShow etc.) often need more than the 5s default
        # for the click actionability check (stable element, no overlay)
        args += ["--timeout-action", str(config.MCP_ACTION_TIMEOUT)]
        params = StdioServerParameters(command=config.MCP_COMMAND, args=args)
        self._stack = AsyncExitStack()
        try:
            read, write = await self._stack.enter_async_context(stdio_client(params))
            self.session = await self._stack.enter_async_context(ClientSession(read, write))
            await self.session.initialize()
            self.tools = (await self.session.list_tools()).tools
            log.info("MCP started with %d tools: %s",
                     len(self.tools), ", ".join(t.name for t in self.tools))
        except Exception:
            await self.close()
            raise

    async def call(self, name: str, args: dict, retries: int = 1):
        """Returns (text, images as data URLs, is_error).

        Retries once on transient errors (broken pipe, connection reset) which can
        happen when the Playwright subprocess hiccups.  Permanent errors (bad args,
        element not found) are not retried.
        """
        last_err = None
        for attempt in range(1 + retries):
            try:
                res = await self.session.call_tool(name, args)
                texts, images = [], []
                for c in res.content:
                    if c.type == "text":
                        texts.append(c.text)
                    elif c.type == "image":
                        mime = getattr(c, "mime_type", None) or getattr(c, "mimeType", "image/png")
                        images.append(f"data:{mime};base64,{c.data}")
                err = getattr(res, "is_error", None)
                if err is None:
                    err = getattr(res, "isError", False)
                return "\n".join(texts), images, bool(err)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                # Only retry on transient connection errors, not on tool-level errors
                if attempt < retries and any(k in err_str for k in
                        ("broken pipe", "connection reset", "eof", "transport",
                         "stream", "closed", "timeout")):
                    log.warning("MCP call %s attempt %d failed (%s), retrying...",
                                name, attempt + 1, e)
                    await asyncio.sleep(0.5)
                    continue
                raise
        raise last_err  # should not reach here, but just in case

    async def close(self):
        if self._stack:
            try:
                await self._stack.aclose()
            except Exception:
                pass
        self._stack = None
        self.session = None

"""Run the agent from the terminal: python run_cli.py "your task" """
import asyncio
import json
import sys

from app import config
from app.agent import Agent
from app.mcp_client import MCPBrowser


async def main(instruction):
    browser = MCPBrowser()
    await browser.start()

    async def emit(ev):
        if ev["type"] != "screenshot":
            print(json.dumps(ev)[:300])

    async def ask(reason):
        ans = await asyncio.to_thread(input, f"APPROVE? {reason} [y/N] ")
        return ans.strip().lower().startswith("y")

    agent = Agent(browser, emit, ask)
    try:
        final = await asyncio.wait_for(agent.run("cli", instruction), config.TASK_TIMEOUT)
        print("\nSTATUS:", final["status"])
        print("RESULT:", final.get("final_result") or final.get("last_error"))
        print("LLM calls:", agent.llm_calls, "| actions:", final["iteration_count"])
    except asyncio.TimeoutError:
        print("\nSTATUS: failed")
        print(f"RESULT: Task timed out after {config.TASK_TIMEOUT}s "
              "(rate-limit waits, slow page, or too many actions)")
    finally:
        await browser.close()


asyncio.run(main(" ".join(sys.argv[1:]) or "Open example.com and tell me the page heading"))

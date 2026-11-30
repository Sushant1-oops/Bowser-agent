import asyncio
import logging
import uuid

from . import config, db
from .agent import Agent
from .mcp_client import MCPBrowser

log = logging.getLogger("webpilot")


class TaskService:
    """Runs one browser task at a time and fans events out to WebSocket subscribers."""

    def __init__(self):
        self.runner = None
        self.events = {}
        self.subs = {}
        self.approval = None
        self._current_tid = None

    def busy(self):
        return self.runner is not None and not self.runner.done()

    def start(self, instruction: str) -> str:
        if self.busy():
            raise RuntimeError("A task is already running")
        tid = uuid.uuid4().hex[:8]
        db.create_task(tid, instruction)
        self.events[tid] = []
        self.subs[tid] = set()
        self._current_tid = tid
        self.runner = asyncio.create_task(self._run(tid, instruction))
        return tid

    def stop(self, tid) -> bool:
        if self.busy() and tid in self.events:
            self.runner.cancel()
            return True
        return False

    def approve(self, approved: bool) -> bool:
        if self.approval and not self.approval.done():
            self.approval.set_result(approved)
            return True
        return False

    def subscribe(self, tid):
        q = asyncio.Queue()
        self.subs.setdefault(tid, set()).add(q)
        return q, list(self.events.get(tid, []))

    def unsubscribe(self, tid, q):
        self.subs.get(tid, set()).discard(q)

    async def _emit(self, tid, ev):
        if ev["type"] != "screenshot":
            self.events[tid].append(ev)
        for q in list(self.subs.get(tid, ())):
            try:
                q.put_nowait(ev)
            except Exception:
                # Queue might be full or closed; skip rather than crash
                pass
        if ev["type"] == "action":
            try:
                db.log_action(tid, ev["tool"], ev["args"], ev["summary"], ev["ok"])
            except Exception as e:
                log.warning("Failed to log action to DB: %s", e)

    async def _run(self, tid, instruction):
        emit = lambda ev: self._emit(tid, ev)
        browser = MCPBrowser()
        status, result, error = "failed", None, None
        try:
            await emit({"type": "status", "status": "running"})
            await browser.start()

            async def ask(reason):
                self.approval = asyncio.get_running_loop().create_future()
                db.set_status(tid, "waiting_for_approval")
                await emit({"type": "status", "status": "waiting_for_approval"})
                await emit({"type": "approval_required", "reason": reason})
                ok = await self.approval
                db.set_status(tid, "running")
                await emit({"type": "status", "status": "running"})
                return ok

            agent = Agent(browser, emit, ask)
            final = await asyncio.wait_for(agent.run(tid, instruction), config.TASK_TIMEOUT)
            status = final.get("status", "failed")
            result = final.get("final_result")
            error = None if status == "completed" else final.get("last_error")
        except asyncio.TimeoutError:
            error = f"Task timed out after {config.TASK_TIMEOUT}s"
        except asyncio.CancelledError:
            status = "cancelled"
        except Exception as e:
            log.exception("task failed")
            error = str(e)
        finally:
            await browser.close()
        db.finish_task(tid, status, result, error)
        await emit({"type": "done", "status": status, "result": result, "error": error})

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import db
from .tasks import TaskService

logging.basicConfig(level=logging.INFO)
svc = TaskService()


@asynccontextmanager
async def lifespan(app):
    db.init()
    yield


app = FastAPI(title="WebPilot", lifespan=lifespan)


class TaskIn(BaseModel):
    instruction: str


class ApproveIn(BaseModel):
    approved: bool = True


@app.post("/api/tasks")
async def create_task(body: TaskIn):
    if not body.instruction.strip():
        raise HTTPException(400, "Instruction is empty")
    try:
        return {"id": svc.start(body.instruction.strip())}
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/api/tasks")
async def list_tasks():
    return db.list_tasks()


@app.get("/api/tasks/{tid}")
async def get_task(tid: str):
    t = db.get_task(tid)
    if not t:
        raise HTTPException(404, "Task not found")
    return t


@app.post("/api/tasks/{tid}/stop")
async def stop_task(tid: str):
    if not svc.stop(tid):
        raise HTTPException(404, "Task is not running")
    return {"ok": True}


@app.post("/api/tasks/{tid}/approve")
async def approve_task(tid: str, body: ApproveIn):
    if not svc.approve(body.approved):
        raise HTTPException(409, "No approval pending")
    return {"ok": True}


@app.get("/api/tasks/{tid}/logs")
async def task_logs(tid: str):
    return db.get_logs(tid)


@app.websocket("/ws/tasks/{tid}")
async def ws_task(ws: WebSocket, tid: str):
    await ws.accept()
    q, backlog = svc.subscribe(tid)
    try:
        for ev in backlog:
            await ws.send_json(ev)
        if any(e["type"] == "done" for e in backlog):
            return
        while True:
            ev = await q.get()
            await ws.send_json(ev)
            if ev["type"] == "done":
                break
    except WebSocketDisconnect:
        pass
    except Exception:
        # Handle any unexpected WebSocket errors gracefully
        pass
    finally:
        svc.unsubscribe(tid, q)


@app.get("/")
async def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))

"""
网页版售后客服：python web.py  → 自动打开浏览器 http://127.0.0.1:8002

和 chat.py 用的是同一个 AfterSalesSystem（同一套 LangGraph 图、同一个 checkpointer），
只是把「终端里的 y / n」换成了网页上的按钮，并把 Agent 内部每一步展示出来。

接口：
  GET  /api/state            后端账本（订单 / 退款记录 / 事件）+ 长期记忆 + 是否在等待确认
  GET  /api/trace?since=n    本线程第 n 条之后的链路记录（页面在 Agent 运行时轮询它，做到「一步步亮起来」）
  POST /api/chat             发一句话
  POST /api/confirm          回答确认请求 {confirm: true/false}
  POST /api/reset            重置：清空对话、记忆、链路，后端恢复初始数据
"""
import json
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import ShopBackend
from graph import STATUS_CN, AfterSalesSystem
from shared import DATA_DIR, reset_db, settings
from trace import Tracer

HOST, PORT = "127.0.0.1", 8002
USER, THREAD = "u1", "web"
DB = DATA_DIR / "chat_web.sqlite"
MEM_DB = DATA_DIR / "chat_web_memory.sqlite"
STATIC = Path(__file__).parent / "static"

turn_lock = threading.Lock()   # 同一时刻只跑一轮，避免两个请求同时改图的状态
system: AfterSalesSystem | None = None


def new_system() -> AfterSalesSystem:
    return AfterSalesSystem(ShopBackend(), DB, trace_path=DATA_DIR / "web_traces.jsonl", flaky_network=0.3)


# ---------- 视图：把内部对象整理成页面需要的形状 ----------
def pending_plan():
    """当前是否停在「等待确认」。进程重启后 checkpoint 还在，所以刷新页面也能把这张确认卡恢复出来。"""
    snap = system.graph.get_state({"configurable": {"thread_id": THREAD}})
    if not snap.next:
        return None
    payload = getattr(snap.tasks[0], "interrupts", None) if snap.tasks else None
    return payload[0].value if payload else None


def backend_view(b: ShopBackend) -> dict:
    orders = []
    for o in b.list_orders(USER):
        refunded = round(sum(r["amount"] for r in b.refunds if r["order_id"] == o["order_id"]), 2)
        orders.append({"order_id": o["order_id"], "item": o["item"], "amount": o["amount"], "status": o["status"],
                       "status_cn": STATUS_CN[o["status"]], "refunded": refunded, "paid_at": o["paid_at"][:10]})
    return {"orders": orders, "refunds": list(b.refunds), "idempotency_keys": len(b.idempotency),
            "events": b.log[-8:], "clock": b.now.strftime("%Y-%m-%d %H:%M")}


def state_view() -> dict:
    """页面刷新 / 服务重启后靠这些信息恢复现场：已对话几轮、上一轮调了哪些工具、是否在等待确认。"""
    vals = system.graph.get_state({"configurable": {"thread_id": THREAD}}).values or {}
    rounds = sum(1 for m in vals.get("messages", []) if getattr(m, "type", "") in ("human", "user"))
    return {"backend": backend_view(system.backend), "memory": system.memory.get(USER),
            "pending": pending_plan(), "model": settings.chat_model, "has_key": settings.has_key,
            "rounds": rounds, "last_tool_calls": vals.get("tool_calls", [])}


def trace_entries() -> list[dict]:
    return system.tracer.replay(THREAD)


def run(fn) -> dict:
    """执行一轮并把这一轮新增的链路记录一起返回。任何异常都转成 JSON，不让页面卡在「思考中」。"""
    with turn_lock:
        before = len(trace_entries())
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001
            result = {"status": "error", "message": f"{type(exc).__name__}: {exc}"[:300]}
        entries = trace_entries()[before:]
        return {"result": result, "trace": entries, "trace_next": before + len(entries), "state": state_view()}


app = FastAPI(title="售后多 Agent 系统")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/state")
def get_state():
    return state_view()


@app.get("/api/trace")
def get_trace(since: int = 0):
    entries = trace_entries()
    return {"items": entries[since:], "next": len(entries)}


class Text(BaseModel):
    text: str


class Confirm(BaseModel):
    confirm: bool


@app.post("/api/chat")
def chat(req: Text):
    if not settings.has_key:
        raise HTTPException(400, "还没有配置 API key：请检查 D:\\ai-demo\\.env 里的 SILICONFLOW_API_KEY")
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "消息不能为空")
    return run(lambda: system.run_turn(USER, THREAD, text))


@app.post("/api/confirm")
def confirm(req: Confirm):
    return run(lambda: system.resume(THREAD, {"confirm": req.confirm, "reason": "用户在网页上确认"}))


@app.post("/api/reset")
def reset():
    """重置演示：换成全新后端，清空对话状态、长期记忆和链路记录（清表而不是删文件）。"""
    global system
    with turn_lock:
        system.close()
        reset_db(DB)
        reset_db(MEM_DB, memory=True)
        system.tracer.path.write_text("", "utf-8")
        system = new_system()
    return {"ok": True, "state": state_view()}


def main():
    global system
    system = new_system()
    print(f"网页版售后客服：http://{HOST}:{PORT}   用户 {USER}   （关闭窗口或按 Ctrl+C 停止）")
    threading.Timer(1.2, lambda: webbrowser.open(f"http://{HOST}:{PORT}")).start()
    try:
        uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
    finally:
        system.close()


if __name__ == "__main__":
    main()

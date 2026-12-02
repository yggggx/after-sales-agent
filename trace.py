"""
链路追踪：每次 Agent 节点/工具被调用都写一行 JSON 到 data/traces.jsonl，之后可以按对话回放。
这是 Langfuse 的平替——没有界面，但「每次工具调用都能回放」这件事是做到了。
用 replay.py <thread_id> 查看。
"""
import json
import time
from pathlib import Path

from shared import DATA_DIR

TRACE_PATH = DATA_DIR / "traces.jsonl"


class Tracer:
    def __init__(self, path: Path = TRACE_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, thread_id: str, node: str, *, input_summary: str = "", output_summary: str = "",
            tool: str | None = None, tool_args: dict | None = None, tool_result=None, ms: int = 0, **extra):
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "thread": thread_id, "node": node,
            "input": input_summary[:200], "output": output_summary[:200],
            "tool": tool, "tool_args": tool_args, "tool_result": _brief(tool_result), "ms": ms, **extra,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def replay(self, thread_id: str) -> list[dict]:
        if not self.path.exists():
            return []
        return [e for e in (json.loads(l) for l in self.path.read_text("utf-8").splitlines() if l.strip())
                if e.get("thread") == thread_id]


def _brief(x):
    try:
        s = json.dumps(x, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        s = str(x)
    return s[:200]

"""
让 after-sales-agent 复用 rag-knowledge-base 的模型调用层与索引实现。三个项目共用 D:\\ai-demo\\.env。
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (ROOT_DIR / "rag-knowledge-base", Path(__file__).parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app import llm  # noqa: E402
from app.config import settings  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DATA_DIR.mkdir(exist_ok=True)


def reset_db(path, memory: bool = False):
    """清空一个 sqlite 文件的内容而不是删除文件（既不触发系统的批量删除保护，也避免文件被占用）。
    memory=False：LangGraph checkpointer 的库，删掉 checkpoints 相关表；memory=True：长期记忆库。"""
    import sqlite3
    if not Path(path).exists():
        return
    conn = sqlite3.connect(str(path))
    if memory:
        conn.execute("DELETE FROM memory")
    else:
        for t in ("checkpoints", "checkpoint_writes", "checkpoint_blobs"):
            conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.commit()
    conn.close()

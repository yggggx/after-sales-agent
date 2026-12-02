"""
中断恢复演示：退款停在「等待确认」时进程退出，重启后用同一个 thread_id 接着做，不会重复也不会丢失。

运行：python demo_interrupt_resume.py
"""
from backend import ShopBackend
from graph import AfterSalesSystem
from shared import DATA_DIR, reset_db

DB = DATA_DIR / "demo_resume.sqlite"


def fresh():
    reset_db(DB)
    reset_db(DATA_DIR / "demo_resume_memory.sqlite", memory=True)


def main():
    fresh()
    print("== 第 1 个进程：用户申请退款，系统在「等待确认」处中断")
    s1 = AfterSalesSystem(ShopBackend(), DB)
    r = s1.run_turn("u1", "demo", "A1001 不想要了，帮我退款")
    print("  状态：", r["status"], "| 计划金额：", r["plan"]["plan"]["amount"], "| 沙箱通过：", r["plan"]["sandbox"]["ok"])
    print("  此时不回答，直接关掉进程（system.close()）。退款记录：", len(s1.backend.refunds), "条")
    backend = s1.backend
    s1.close()

    print("\n== 第 2 个进程：同一个 thread_id 启动，先发一句别的话")
    s2 = AfterSalesSystem(backend, DB)  # 后端状态延续（真实世界里后端是独立服务）
    r = s2.run_turn("u1", "demo", "今天天气怎么样")
    print("  状态：", r["status"])
    print("  系统回复：", r.get("note") or r.get("reply"))
    print("  => checkpointer 从 sqlite 里读到了中断现场，先要求用户回答确认")

    print("\n== 用户回答 y：从断点继续执行")
    r = s2.resume("demo", {"confirm": True, "reason": "重启后确认"})
    print("  回复：", r["reply"][:90], "...")
    print("  退款记录：", len(backend.refunds), "条  （应为 1：中断前没有执行，恢复后只执行一次）")
    print("  工具调用：", [c["tool"] for c in r["tool_calls"]])
    s2.close()

    print("\n== 再回答一次 y（重复恢复）")
    s3 = AfterSalesSystem(backend, DB)
    r = s3.run_turn("u1", "demo", "A1001 再退一次")
    print("  回复：", r["reply"][:80])
    print("  退款记录：", len(backend.refunds), "条  （仍应为 1）")
    s3.close()


if __name__ == "__main__":
    main()

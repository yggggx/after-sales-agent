"""
命令行聊天：python chat.py [--user u1] [--thread t1] [--fresh]
启动后直接打字。涉及退款时会先展示计划与沙箱结果，等你输入 y / n 确认（这就是 LangGraph 的 interrupt）。
  /exit  退出        /trace 打印本对话每一步的调用链路        /state 看长期记忆
进程退出后再用同一个 --thread 启动，对话和「等待确认」的状态都能接着上次继续（checkpointer 存在 sqlite 里）。
"""
import argparse
import json
import sys

from backend import ShopBackend
from graph import AfterSalesSystem
from shared import DATA_DIR, reset_db


def show(result):
    if result["status"] == "awaiting_confirmation":
        payload = result["plan"]
        plan, sb = payload.get("plan", {}), payload.get("sandbox", {})
        print(f"\n[需要确认] {('取消订单' if payload.get('action') == 'cancel' else '退款')}计划：")
        print(f"   订单 {plan.get('order_id')}（{plan.get('item')}）  退款 {plan.get('amount', 0):.2f} 元")
        print(f"   依据：{'；'.join(plan.get('policy_basis', []))}")
        print(f"   沙箱试跑：{'通过' if sb.get('ok') else '未通过'}  {sb.get('diff')}")
        print(f"   幂等键 {plan.get('idempotency_key')}")
        if result.get("drafts"):
            print("\n".join(result["drafts"]))
        return
    if result.get("note"):
        print(result["note"])
    print("\n客服：" + result["reply"])
    if result.get("handoff"):
        print("   （已转人工）")
    tools = [c["tool"] for c in result.get("tool_calls", [])]
    if tools:
        print("   工具调用：" + " -> ".join(tools))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="u1")
    ap.add_argument("--thread", default="t1")
    ap.add_argument("--fresh", action="store_true", help="删掉旧 checkpoint 和记忆，重新开始")
    args = ap.parse_args()
    db = DATA_DIR / f"chat_{args.thread}.sqlite"
    if args.fresh:
        reset_db(db)
        reset_db(DATA_DIR / f"chat_{args.thread}_memory.sqlite", memory=True)

    system = AfterSalesSystem(ShopBackend(), db, flaky_network=0.25)
    print(f"用户 {args.user}，对话 {args.thread}。直接打字，/exit 退出，/trace 看链路，/state 看长期记忆")
    try:
        while True:
            text = input("\n你：").strip()
            if not text:
                continue
            if text == "/exit":
                break
            if text == "/trace":
                for e in system.tracer.replay(args.thread):
                    print(f"  {e['node']:10s} {e['ms']:5d}ms  tool={e.get('tool')}  {e['output'][:70]}")
                continue
            if text == "/state":
                print(json.dumps(system.memory.get(args.user), ensure_ascii=False, indent=2))
                continue
            result = system.run_turn(args.user, args.thread, text)
            show(result)
            while result["status"] == "awaiting_confirmation":
                ans = input("确认执行？(y/n)：").strip().lower()
                if ans not in ("y", "n"):
                    continue
                result = system.resume(args.thread, {"confirm": ans == "y", "reason": "用户在终端确认"})
                show(result)
        print("\n后端状态：" + json.dumps(system.backend.summary(), ensure_ascii=False))
    finally:
        system.close()


if __name__ == "__main__":
    main()

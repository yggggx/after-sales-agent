"""
回放某次对话的链路：python replay.py <thread_id>
每行是一次节点调用：哪个节点、耗时、调了什么工具、产出了什么。
"""
import sys

from trace import Tracer


def main():
    if len(sys.argv) < 2:
        raise SystemExit("用法：python replay.py <thread_id>   （thread_id 在回归报告里，或用 chat.py 的 --thread）")
    entries = Tracer().replay(sys.argv[1])
    if not entries:
        raise SystemExit("没有这个 thread 的记录")
    last_turn = None
    for e in entries:
        if e["node"] == "router":
            print(f"\n用户：{e['input']}")
            print(f"  路由结果：{e['output']}")
        elif e.get("tool"):
            args = e.get("tool_args") or {}
            brief = ", ".join(f"{k}={str(v)[:28]}" for k, v in args.items())
            print(f"  [{e['node']:10s} {e['ms']:5d}ms] 调用 {e['tool']}({brief}) -> {str(e.get('tool_result'))[:60]}")
        else:
            print(f"  [{e['node']:10s} {e['ms']:5d}ms] {e['output'][:100]}")
    print(f"\n共 {len(entries)} 步。")


if __name__ == "__main__":
    main()

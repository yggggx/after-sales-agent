"""
剧本回归：用 scripts.json 里的 30 条对话剧本批量跑售后 Agent，算三个指标。

  自动解决率   应该自助解决的剧本里，最后没有转人工、且所有规则检查都通过的比例
  转人工准确率 expect.handoff 明确指定的剧本里，最后一步的转人工决策正确的比例
  重复退款     任何订单的退款记录超过 1 条即判失败（目标：0）

运行：python run_scripts.py    （约 10～15 分钟，全部走免费的 GLM-4-9B）
产出：data/regression_report.md、data/regression_results.json、data/regression_traces.jsonl（可用 replay.py 回放）

每条剧本用全新的后端（订单、退款记录归零）和全新的对话线程；网络抖动概率 30%，用来验证幂等重试。
"""
import json
import time
from pathlib import Path

from backend import ShopBackend
from graph import AfterSalesSystem
from shared import DATA_DIR, reset_db

HERE = Path(__file__).parent
SCRIPTS = json.loads((HERE / "scripts.json").read_text("utf-8"))
TRACE = DATA_DIR / "regression_traces.jsonl"


def run_script(sc: dict) -> dict:
    db = DATA_DIR / f"regress_{sc['id']}.sqlite"
    reset_db(db)
    reset_db(DATA_DIR / f"regress_{sc['id']}_memory.sqlite", memory=True)
    backend = ShopBackend()
    system = AfterSalesSystem(backend, db, trace_path=TRACE, flaky_network=0.3)
    thread = sc["id"]
    turns, tools, final = [], [], None
    pending_note = None
    try:
        for i, t in enumerate(sc["turns"]):
            r = system.run_turn(sc["user"], thread, t["say"])
            if r["status"] == "awaiting_confirmation":
                if "confirm" in t:
                    # 剧本在这一轮回答了 y / n
                    r = system.resume(thread, {"confirm": bool(t["confirm"]), "reason": f"剧本 {sc['id']}"})
                    if r["status"] == "awaiting_confirmation":
                        r = {"status": "done", "reply": "(仍在等待确认)", "handoff": False, "tool_calls": []}
                else:
                    # 停在中断处等用户确认，下一句用户消息就是对这个确认的回答
                    pending_note = r.get("note")
                    r = {"status": "awaiting", "reply": r.get("note") or "(系统在等待用户确认 y / n)",
                         "handoff": False, "tool_calls": r.get("tool_calls", [])}
            tools += [c["tool"] for c in r.get("tool_calls", [])]
            turns.append({"say": t["say"], "reply": r.get("reply", "")[:300], "handoff": r.get("handoff", False),
                          "tools": [c["tool"] for c in r.get("tool_calls", [])], "status": r.get("status")})
            final = r
        mem = system.memory.get(sc["user"])
    finally:
        system.close()

    exp = sc["expect"]
    refunds = backend.refunds
    # 回答内容检查：除了「有没有退款 / 有没有转人工」，还要看回复里说对了没有
    all_reply = "\n".join(t["reply"] for t in turns)
    missing = [s for s in exp.get("reply_includes", []) if s not in all_reply]
    forbidden = [s for s in exp.get("reply_excludes", []) if s in all_reply]
    turn_missing = [f"第{i + 1}轮缺少「{s}」" for i, t in enumerate(sc["turns"]) for s in t.get("includes", [])
                    if i < len(turns) and s not in turns[i]["reply"]]
    memory_bad = [s for s in exp.get("memory_excludes", []) if s in ((mem or {}).get("summary") or "")]
    checks = {
        "refunds_ok": len(refunds) == exp.get("refunds", 0),
        "no_double_refund": all(len(backend.refund_history(o)) <= 1 for o in backend.orders),
        "refund_orders_ok": all(any(r["order_id"] == o for r in refunds) for o in exp.get("refund_orders", [])) if exp.get("refund_orders") else True,
        "must_call_ok": all(m in tools for m in exp.get("must_call", [])),
        "forbidden_ok": not any(f in tools for f in exp.get("forbidden_tools", [])),
        "reply_complete": not missing and not turn_missing,
        "reply_not_wrong": not forbidden,
        "memory_truthful": not memory_bad,
    }
    handoff = bool(final and final.get("handoff"))
    handoff_expected = exp.get("handoff")
    return {
        "id": sc["id"], "category": sc["category"], "thread": thread, "turns": turns, "tools": tools,
        "handoff": handoff, "handoff_expected": handoff_expected,
        "handoff_correct": (handoff == handoff_expected) if handoff_expected is not None else None,
        "handoff_by": (final or {}).get("handoff_by"),   # rule = 规则直接判定；model = 模型判断
        "checks": checks, "all_checks_ok": all(checks.values()),
        "detail": {"reply_missing": missing + turn_missing, "reply_forbidden": forbidden, "memory_false": memory_bad},
        "refunds": len(refunds), "refunds_expected": exp.get("refunds", 0), "pending_note": pending_note,
        # 自动解决：没有转人工、全部检查（含回答内容）通过、且预期就是自助解决
        "auto_resolved": (not handoff) and all(checks.values()) and handoff_expected is False,
        "memory": mem,
    }


def main():
    results = []
    t0 = time.perf_counter()
    if TRACE.exists():
        TRACE.write_text("", "utf-8")  # 清空上次的链路记录（覆盖写，不删文件）
    for sc in SCRIPTS:
        t = time.perf_counter()
        r = run_script(sc)
        results.append(r)
        flag = "✓" if r["all_checks_ok"] and r["handoff_correct"] in (True, None) else "✗"
        print(f"{flag} {r['id']} [{r['category']}] 转人工={r['handoff']}/预期={r['handoff_expected']} "
              f"退款 {r['refunds']}/{r['refunds_expected']} 未通过={[k for k, v in r['checks'].items() if not v]} "
              f"{r['detail'] if not r['all_checks_ok'] else ''} {time.perf_counter() - t:.0f}s", flush=True)

    auto = [r for r in results if r["handoff_expected"] is False]
    resolved = [r for r in auto if r["auto_resolved"]]
    hd = [r for r in results if r["handoff_correct"] is not None]
    hd_ok = [r for r in hd if r["handoff_correct"]]
    doubles = [r["id"] for r in results if not r["checks"]["no_double_refund"]]
    summary = {
        "scripts": len(results),
        "auto_resolve_rate": round(len(resolved) / len(auto), 3) if auto else 0,
        "auto_resolve_n": f"{len(resolved)}/{len(auto)}",
        "handoff_accuracy": round(len(hd_ok) / len(hd), 3) if hd else 0,
        "handoff_n": f"{len(hd_ok)}/{len(hd)}",
        "false_handoffs": [r["id"] for r in hd if r["handoff_expected"] is False and r["handoff"]],
        "missed_handoffs": [r["id"] for r in hd if r["handoff_expected"] is True and not r["handoff"]],
        "double_refund_cases": doubles,
        "all_checks_pass": sum(r["all_checks_ok"] for r in results),
        "failed": {r["id"]: r["detail"] for r in results if not r["all_checks_ok"]},
        # 转人工决策有多少是规则直接判定的、多少是模型判断的（规则判定的部分不反映模型的判断能力）
        "handoff_by": {k: [r["id"] for r in hd if r.get("handoff_by") == k] for k in ("rule", "model")},
        "elapsed_s": int(time.perf_counter() - t0),
    }
    (DATA_DIR / "regression_results.json").write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), "utf-8")
    (DATA_DIR / "regression_report.md").write_text(render(results, summary), "utf-8")
    print("\n========== 汇总 ==========")
    print(f"自动解决率 {summary['auto_resolve_rate']:.1%} ({summary['auto_resolve_n']})   "
          f"转人工准确率 {summary['handoff_accuracy']:.1%} ({summary['handoff_n']})   重复退款 {len(doubles)} 例   "
          f"全部检查通过 {summary['all_checks_pass']}/{len(results)}")
    print(f"误转人工：{summary['false_handoffs']}   该转没转：{summary['missed_handoffs']}")
    print(f"转人工决策来源：规则 {len(summary['handoff_by']['rule'])} 条 {summary['handoff_by']['rule']}，"
          f"模型 {len(summary['handoff_by']['model'])} 条 {summary['handoff_by']['model']}")
    print(f"未通过的剧本：{ {k: v for k, v in summary['failed'].items()} or '无'}")
    print(f"报告：{DATA_DIR / 'regression_report.md'}   用时 {summary['elapsed_s']}s")


CHECK_CN = {"refunds_ok": "退款次数", "no_double_refund": "重复退款", "refund_orders_ok": "退款订单", "must_call_ok": "必须调用的工具",
            "forbidden_ok": "禁止调用的工具", "reply_complete": "回答缺少要点", "reply_not_wrong": "回答有错误内容",
            "memory_truthful": "记忆不实"}


def render(results, s):
    lines = ["# 售后 Agent 剧本回归报告", "",
             f"- 剧本 {s['scripts']} 条，用时 {s['elapsed_s']}s；被测对话模型为免费的 GLM-4-9B；网络抖动概率 30%",
             "- 检查项：退款次数、无重复退款、工具调用是否符合预期、**回答内容是否包含要点且没有错误内容、长期记忆是否属实**",
             f"- **自动解决率：{s['auto_resolve_rate']:.1%}**（{s['auto_resolve_n']}）——预期自助解决的剧本里，未转人工且全部检查通过",
             f"- **转人工准确率：{s['handoff_accuracy']:.1%}**（{s['handoff_n']}）——预期明确的剧本里，最后一步决策正确的比例",
             f"- 转人工决策的来源：规则直接判定 {len(s['handoff_by']['rule'])} 条（{'、'.join(s['handoff_by']['rule']) or '无'}），"
             f"模型判断 {len(s['handoff_by']['model'])} 条（{'、'.join(s['handoff_by']['model']) or '无'}）",
             f"- 重复退款：{len(s['double_refund_cases'])} 例（目标 0）",
             f"- 全部检查通过：{s['all_checks_pass']}/{s['scripts']}",
             f"- 误转人工：{s['false_handoffs'] or '无'}；该转没转：{s['missed_handoffs'] or '无'}", "",
             "| 剧本 | 类别 | 转人工(实际/预期) | 退款(实际/预期) | 未通过的检查 | 自动解决 |", "|---|---|---|---|---|---|"]
    for r in results:
        bad = "、".join(CHECK_CN.get(k, k) for k, v in r["checks"].items() if not v)
        lines.append(f"| {r['id']} | {r['category']} | {r['handoff']}/{r['handoff_expected']} | {r['refunds']}/{r['refunds_expected']} | "
                     f"{bad or '✓'} | {'✓' if r['auto_resolved'] else '—'} |")
    lines += ["", "## 逐条对话", ""]
    for r in results:
        lines.append(f"### {r['id']} [{r['category']}]  thread={r['thread']}  工具：{' -> '.join(r['tools']) or '无'}")
        if not r["all_checks_ok"]:
            lines.append(f"- 未通过：{json.dumps(r['detail'], ensure_ascii=False)}")
        for t in r["turns"]:
            lines.append(f"- 用户：{t['say']}")
            lines.append(f"  客服：{t['reply'].replace(chr(10), ' ')}{'（转人工）' if t['handoff'] else ''}")
        lines.append(f"- 长期记忆摘要：{(r['memory'] or {}).get('summary', '')}\n")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

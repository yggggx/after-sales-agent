"""
「重复退款」事故复现与修复 —— 不依赖大模型、不需要网络，纯后端逻辑，结果确定。

第一版（有 bug）：客服 Agent 直接调退款接口。
  接口偶尔会「响应丢失」：钱已经退了，但调用方收到超时，以为失败 -> 重试 -> 又退一次。
修复版：计划生成 -> 沙箱试跑 -> 人工确认（这里省略，由 graph 里的 interrupt 负责）-> 带幂等键提交。
  同一个 key 重试，接口只会真正执行一次。

运行：python demo_refund_safety.py
"""
from backend import ShopBackend
import refund_safety as rs


def section(title):
    print("\n" + "=" * 8 + " " + title + " " + "=" * 8)


def naive_refund(backend: ShopBackend, order_id: str, retries: int = 2):
    """第一版：直连退款接口，没有幂等键，超时就重试。"""
    order = backend.get_order(order_id, "u1")
    attempts = []
    for i in range(retries + 1):
        try:
            r = backend.refund(order_id, order["amount"], lose_response=(i == 0), source="naive")
            attempts.append(("ok", r["refund_id"]))
            return attempts
        except TimeoutError as exc:
            attempts.append(("timeout", str(exc)[:30]))
    return attempts


def safe_refund(backend: ShopBackend, order_id: str):
    """修复版：计划 -> 沙箱 -> 幂等键提交（同样让它第一次响应丢失）。
    返回 (计划, 沙箱报告, 提交结果, 沙箱之后真实后端的退款条数)。"""
    plan = rs.make_plan(backend, "u1", order_id, reason="no_longer_needed")
    sandbox = rs.sandbox_dry_run(backend, plan)
    after_sandbox = len(backend.refund_history(order_id))  # 沙箱跑完，真实后端应该一动不动
    if not sandbox["ok"]:
        return plan, sandbox, None, after_sandbox
    try:
        r = rs.submit(backend, plan, lose_response=True)  # 第一次响应故意丢失
    except TimeoutError as exc:
        return plan, sandbox, {"error": str(exc), "attempts": [{"error": str(exc)}]}, after_sandbox
    return plan, sandbox, r, after_sandbox


def main():
    section("第一版：直连退款接口，响应丢失后重试（后端没有任何去重）")
    b1 = ShopBackend(dedupe_by_order=False)
    attempts = naive_refund(b1, "A1001")
    for a in attempts:
        print(f"  调用结果：{a[0]:8s} {a[1]}")
    s1 = b1.summary()
    print(f"  A1001 实付 399.00 元，退款记录 {len(b1.refund_history('A1001'))} 条，"
          f"退款总额 {s1['amount_by_order'].get('A1001', 0):.2f} 元  <-- 退了两次，事故")

    section("修复版：计划 -> 沙箱试跑 -> 幂等键提交，同样遇到响应丢失")
    b2 = ShopBackend()
    plan, sandbox, result, after_sandbox = safe_refund(b2, "A1001")
    print(f"  退款计划：订单 {plan['order_id']}，{plan['amount']:.2f} 元，依据 {plan['policy_basis']}")
    print(f"  幂等键：  {plan['idempotency_key']}")
    print(f"  沙箱试跑：{'通过' if sandbox['ok'] else '未通过'}，预计变化 {sandbox['diff']}")
    print(f"  沙箱阶段真实后端的退款记录：{after_sandbox} 条（应为 0，沙箱只在副本上跑）")
    print(f"  第 1 次提交：{result['attempts'][0]['error']}")
    print(f"  第 2 次提交（同一个 key）：成功，退款单号 {result['refund_id']}，"
          f"deduplicated={result['deduplicated']}")
    s2 = b2.summary()
    print(f"  A1001 退款记录 {len(b2.refund_history('A1001'))} 条，退款总额 {s2['amount_by_order'].get('A1001', 0):.2f} 元  <-- 只退一次")

    section("再提交一次同一个 key")
    again = b2.refund("A1001", plan["amount"], idempotency_key=plan["idempotency_key"], source="agent")
    print(f"  deduplicated={again['deduplicated']}，返回的退款单号和第一次一样：{again['refund_id'] == result['refund_id']}")
    print(f"  A1001 退款记录仍然 {len(b2.refund_history('A1001'))} 条")

    section("24 小时去重：换一个 key、甚至不带 key 直接调接口")
    try:
        b2.refund("A1001", 389.0, source="naive")
    except Exception as exc:  # noqa: BLE001
        print(f"  不带 key 再退：被拒绝 -> {type(exc).__name__}: {exc}")
    b2.tick(hours=25)
    try:
        b2.refund("A1001", 389.0, idempotency_key="another-key", source="naive")
    except Exception as exc:  # noqa: BLE001
        print(f"  25 小时后换 key 再退：仍被拒绝 -> {type(exc).__name__}: {exc}")
    print(f"  A1001 退款记录仍然 {len(b2.refund_history('A1001'))} 条  <-- 重复操作归零")

    section("沙箱拦截：想退 9999 元")
    b3 = ShopBackend()
    plan = rs.make_plan(b3, "u1", "A1001", reason="no_longer_needed")
    plan["amount"] = 9999.0
    sb = rs.sandbox_dry_run(b3, plan)
    print(f"  沙箱结果 ok={sb['ok']}，违规项：{sb['violations']}")
    print(f"  真实后端退款记录 {len(b3.refunds)} 条（应为 0，计划没有被执行）")

    section("政策拦截：超过 30 天的订单")
    b4 = ShopBackend()
    try:
        rs.make_plan(b4, "u1", "A1003")
    except rs.PolicyError as exc:
        print(f"  PolicyError: {exc.reason} {exc.suggestion}")


if __name__ == "__main__":
    main()

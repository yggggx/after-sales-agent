"""
退款安全流程：计划生成 -> 沙箱试跑 -> 人工确认（在 graph 里用 interrupt 做）-> 幂等键提交。

为什么需要这三步？
  - 直接调退款接口，一旦网络超时、客户端重试、或用户连点两次，钱就退两次。
  - 「计划」先把要做的事写成结构化数据，可以被检查；
  - 「沙箱」把计划在后端的深拷贝上跑一遍，检查不变量（金额不超、订单没退过、归属正确），有问题就不执行；
  - 「幂等键」让真实接口对同一 key 只执行一次，重试多少次都安全。
"""
import copy
import hashlib

from backend import BackendError, ShopBackend

SHIPPING_FEE_NON_QUALITY = 10.0   # 非质量问题退货，运费买家承担
OPENED_ITEM_FEE_RATE = 0.15        # 已拆封收 15% 折旧费
REFUND_WINDOW_DAYS = 30
BIG_AMOUNT = 5000.0                # 超过这个金额需要人工


class PolicyError(Exception):
    def __init__(self, reason: str, suggestion: str = ""):
        super().__init__(reason)
        self.reason, self.suggestion = reason, suggestion


def make_idempotency_key(user_id: str, order_id: str, amount: float) -> str:
    """同一个用户、同一订单、同一金额 -> 同一个 key。重试时 key 不变，接口就能去重。"""
    return "refund:" + hashlib.sha1(f"{user_id}|{order_id}|{amount:.2f}".encode()).hexdigest()[:16]


def make_plan(backend: ShopBackend, user_id: str, order_id: str, *, reason: str | None = None,
              opened: bool | None = None, amount: float | None = None) -> dict:
    """根据售后政策生成退款计划。不符合政策的直接抛 PolicyError，根本不会走到执行那一步。"""
    order = backend.get_order(order_id, user_id)  # 不存在 / 不是本人的会在这里抛错
    age_days = (backend.now - _parse(order["paid_at"])).days
    history = backend.refund_history(order_id)
    if history:
        last = history[-1]
        raise PolicyError(f"订单 {order_id} 已经有一笔退款（单号 {last['refund_id']}，{last['amount']:.2f} 元，"
                          f"{last['created_at'][5:16]} 提交），不能重复申请。")
    if order["status"] == "refunded" or order["refunded"] >= order["amount"] - 1e-6:
        raise PolicyError(f"订单 {order_id} 已经全额退款（{order['refunded']:.2f} 元），不能重复退款。")
    if order["status"] == "shipped":
        raise PolicyError("订单还在运输中，按政策需要等签收后再申请退款。", "签收后再来申请，或转人工加急。")
    if age_days > REFUND_WINDOW_DAYS:
        raise PolicyError(f"订单签收已 {age_days} 天，超过了 30 天退款时限。", "如需申诉可以转人工。")

    if amount is None:
        amount = order["amount"] - order["refunded"]
        basis = []
        if order["status"] == "delivered" and reason != "quality":
            amount = max(0.0, amount - SHIPPING_FEE_NON_QUALITY)
            basis.append("非质量问题退货运费 10 元由买家承担")
        if opened:
            amount = round(amount * (1 - OPENED_ITEM_FEE_RATE), 2)
            basis.append("已拆封收取 15% 折旧费")
        if reason == "quality":
            basis.append("质量问题运费由平台承担")
        amount = round(amount, 2)
    else:
        basis = ["按用户要求金额（仍需通过沙箱校验）"]

    if order["amount"] > BIG_AMOUNT:
        raise PolicyError(f"订单金额 {order['amount']:.2f} 元超过 5000 元，需要人工审核退款。", "为您转接人工客服。")

    return {
        "action": "refund", "user_id": user_id, "order_id": order_id, "item": order["item"],
        "amount": amount, "reason": reason or "unspecified", "opened": opened,
        "idempotency_key": make_idempotency_key(user_id, order_id, amount),
        "policy_basis": basis or ["全额退款"], "order_status": order["status"], "age_days": age_days,
    }


def sandbox_dry_run(backend: ShopBackend, plan: dict) -> dict:
    """在后端的深拷贝上执行计划，检查不变量。真实后端不受影响。"""
    sim = backend.clone()  # 沙箱：后端数据的完整副本，怎么折腾都不影响真实状态
    before = sim.snapshot()
    report = {"ok": False, "violations": [], "diff": {}, "error": None}
    try:
        result = sim.refund(plan["order_id"], plan["amount"], idempotency_key=plan["idempotency_key"], source="sandbox")
    except (BackendError, TimeoutError) as exc:
        report["error"] = f"{getattr(exc, 'code', type(exc).__name__)}: {exc}"
        report["violations"].append("沙箱执行失败：" + report["error"])
        return report
    after = sim.snapshot()
    order_before, order_after = before["orders"][plan["order_id"]], after["orders"][plan["order_id"]]
    refunds_after = [r for r in after["refunds"] if r["order_id"] == plan["order_id"]]
    report["diff"] = {
        "order_status": f"{order_before['status']} -> {order_after['status']}",
        "refunds_for_order": f"{len([r for r in before['refunds'] if r['order_id'] == plan['order_id']])} -> {len(refunds_after)}",
        "refund_amount": plan["amount"], "deduplicated": result.get("deduplicated"),
    }
    # 不变量
    if len(refunds_after) != 1:
        report["violations"].append(f"执行后该订单应有且只有 1 条退款记录，实际 {len(refunds_after)} 条")
    total = sum(r["amount"] for r in refunds_after)
    if total > order_after["amount"] + 1e-6:
        report["violations"].append(f"退款总额 {total:.2f} 超过实付 {order_after['amount']:.2f}")
    if abs(total - plan["amount"]) > 0.01:
        report["violations"].append(f"实际退款 {total:.2f} 与计划金额 {plan['amount']:.2f} 不一致")
    if order_after["user_id"] != plan["user_id"]:
        report["violations"].append("订单归属与申请人不一致")
    if not result.get("deduplicated"):
        report["ok"] = not report["violations"]
    else:
        report["ok"] = False
        report["violations"].append("沙箱发现这是重复提交（同一幂等键已执行过）")
    return report


def submit(backend: ShopBackend, plan: dict, *, lose_response: bool = False, retries: int = 2) -> dict:
    """幂等提交。带同一个 key 重试：第一次即使响应丢了，第二次也会拿到同一个结果，不会重复退款。"""
    attempts = []
    for i in range(retries + 1):
        try:
            r = backend.refund(plan["order_id"], plan["amount"], idempotency_key=plan["idempotency_key"],
                               lose_response=(lose_response and i == 0), source="agent")
            return r | {"attempts": attempts + [{"n": i + 1, "ok": True}]}
        except BackendError:
            raise  # 业务错误（已退款 / 超额）重试也没用，直接抛出
        except TimeoutError as exc:
            attempts.append({"n": i + 1, "ok": False, "error": str(exc)})
    raise TimeoutError("重试后仍未收到确认，但幂等键保证不会重复退款，可稍后查询退款记录")


def _parse(ts: str):
    from datetime import datetime
    return datetime.fromisoformat(ts)

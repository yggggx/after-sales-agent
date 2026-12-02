"""
模拟电商后端 —— 整个项目的「靶场」。不连任何真实服务，全部在内存里。

它故意做得像真实接口一样"不可靠"：
  - refund() 非幂等：每调一次就退一次款，重复调用 = 重复退款
  - 可能"响应丢失"：钱已经退了，但调用方因为超时以为失败了（lose_response=True）
  - 并发请求时没有加锁（真实世界里常见）
这就是「同一订单重复退款」bug 的温床。

只有带上 idempotency_key 调用，接口才会去重：同一个 key 只会真正执行一次。
"""
import copy
import threading
import time
import uuid
from datetime import datetime, timedelta


class BackendError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class ShopBackend:
    DEDUPE_WINDOW = timedelta(hours=24)  # 同一订单 24 小时内的重复退款请求一律拒绝

    def __init__(self, dedupe_by_order: bool = True):
        # dedupe_by_order=False 模拟「第一版」后端：没有任何去重，重试就重复退款
        # dedupe_by_order=True  是修复后加上的「24 小时内同一订单拒绝重复退款」兜底
        self.dedupe_by_order = dedupe_by_order
        self.lock = threading.Lock()
        self.now = datetime(2026, 12, 2, 12, 0, 0)  # 可拨动的时钟，方便演示"24 小时后"
        self.orders: dict[str, dict] = {}
        self.refunds: list[dict] = []
        self.idempotency: dict[str, dict] = {}  # key -> {"refund_id", "order_id", "amount", "created_at"}
        self.log: list[dict] = []
        self.seed()

    # ---------- 造数据 ----------
    def seed(self):
        data = [
            ("A1001", "u1", 399.00, "delivered", -3),   # 3 天前送达，可退
            ("A1002", "u1", 2198.00, "shipped", -1),    # 运输中
            ("A1003", "u1", 49.90, "delivered", -40),   # 超过 30 天
            ("A1004", "u1", 129.00, "paid", -0.2),        # 5 小时前付款，未发货，可自助取消
            ("A1005", "u2", 899.00, "delivered", -5),
            ("A1006", "u2", 59.00, "delivered", -2),
        ]
        items = {"A1001": "机械键盘", "A1002": "显示器", "A1003": "数据线", "A1004": "鼠标", "A1005": "手机", "A1006": "手机壳"}
        for oid, uid, amount, status, days in data:
            self.orders[oid] = {
                "order_id": oid, "user_id": uid, "amount": amount, "status": status,
                "paid_at": (self.now + timedelta(days=days)).isoformat(timespec="seconds"),
                "item": items[oid],
            }

    def tick(self, hours: float):
        """把时钟往前拨 hours 小时（演示 24 小时去重窗口用）。"""
        self.now += timedelta(hours=hours)

    # ---------- 查询 ----------
    def get_order(self, order_id: str, user_id: str) -> dict:
        o = self.orders.get(order_id)
        if not o:
            raise BackendError("NOT_FOUND", f"订单 {order_id} 不存在")
        if o["user_id"] != user_id:
            raise BackendError("FORBIDDEN", "这个订单不属于当前用户")
        return copy.deepcopy(o) | {"refunded": round(sum(r["amount"] for r in self.refunds if r["order_id"] == order_id), 2)}

    def list_orders(self, user_id: str) -> list[dict]:
        return [copy.deepcopy(o) for o in self.orders.values() if o["user_id"] == user_id]

    def refund_history(self, order_id: str) -> list[dict]:
        return [copy.deepcopy(r) for r in self.refunds if r["order_id"] == order_id]

    # ---------- 退款接口 ----------
    def refund(self, order_id: str, amount: float, *, idempotency_key: str | None = None,
               lose_response: bool = False, source: str = "api") -> dict:
        """
        退款。故意模仿真实接口的两个坑：
          1. 不带 idempotency_key 时，每调一次退一次
          2. lose_response=True：退款已经执行，但调用方会收到 TimeoutError（网络抖动）
        返回 {"refund_id", "order_id", "amount", "created_at", "deduplicated"}。
        """
        with self.lock:
            if idempotency_key and idempotency_key in self.idempotency:
                hit = self.idempotency[idempotency_key]
                self._log("refund_deduplicated", order_id, key=idempotency_key)
                return hit | {"deduplicated": True}

            order = self.orders.get(order_id)
            if not order:
                raise BackendError("NOT_FOUND", f"订单 {order_id} 不存在")
            recent = [r for r in self.refunds if r["order_id"] == order_id and
                      (self.now - datetime.fromisoformat(r["created_at"])) < self.DEDUPE_WINDOW] if self.dedupe_by_order else []
            if recent:
                raise BackendError("DUPLICATE_REFUND", f"订单 {order_id} 在 24 小时内已有退款记录，拒绝重复退款")
            # 以下两项校验（按订单统计已退金额、拒绝超退 / 重复退）是修复后新加的兜底；v1 后端没有
            refunded = sum(r["amount"] for r in self.refunds if r["order_id"] == order_id)
            if self.dedupe_by_order:
                if refunded + amount > order["amount"] + 1e-6:
                    raise BackendError("AMOUNT_EXCEEDED", f"退款金额 {amount} 超过可退金额 {order['amount'] - refunded:.2f}")
                if order["status"] == "refunded" and refunded >= order["amount"] - 1e-6:
                    raise BackendError("ALREADY_REFUNDED", f"订单 {order_id} 已全额退款")

            refund = {"refund_id": "R" + uuid.uuid4().hex[:8].upper(), "order_id": order_id, "amount": round(amount, 2),
                      "created_at": self.now.isoformat(timespec="seconds"), "source": source}
            self.refunds.append(refund)                 # <-- 真实的副作用：这里一执行钱就出去了
            if refunded + amount >= order["amount"] - 1e-6:
                order["status"] = "refunded"
            if idempotency_key:
                self.idempotency[idempotency_key] = copy.deepcopy(refund)
            self._log("refund_executed", order_id, amount=amount, key=idempotency_key, source=source)

        if lose_response:
            time.sleep(0.05)
            raise TimeoutError(f"调用 refund({order_id}) 超时，不知道有没有成功")  # 响应丢了，但钱已经退了
        return refund | {"deduplicated": False}

    def clone(self) -> "ShopBackend":
        """给沙箱用的深拷贝：复制全部数据状态，但锁和线程相关对象不复制。"""
        other = ShopBackend.__new__(ShopBackend)
        other.lock = threading.Lock()
        other.dedupe_by_order = self.dedupe_by_order
        other.now = self.now
        other.orders = copy.deepcopy(self.orders)
        other.refunds = copy.deepcopy(self.refunds)
        other.idempotency = copy.deepcopy(self.idempotency)
        other.log = copy.deepcopy(self.log)
        return other

    def snapshot(self) -> dict:
        return {"orders": copy.deepcopy(self.orders), "refunds": copy.deepcopy(self.refunds),
                "idempotency": copy.deepcopy(self.idempotency)}

    def _log(self, event, order_id, **extra):
        self.log.append({"t": self.now.isoformat(timespec="seconds"), "event": event, "order_id": order_id, **extra})

    def summary(self) -> dict:
        by_order: dict[str, float] = {}
        for r in self.refunds:
            by_order[r["order_id"]] = by_order.get(r["order_id"], 0) + r["amount"]
        return {"refunds_total": len(self.refunds), "amount_by_order": by_order,
                "order_status": {k: v["status"] for k, v in self.orders.items()}}

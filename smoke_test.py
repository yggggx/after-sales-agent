"""
冒烟测试：不走命令行交互，直接把几段典型对话喂给系统，检查路由、工具调用、人工确认、转人工是否正常。
运行：python smoke_test.py
"""
import json

from backend import ShopBackend
from graph import AfterSalesSystem
from shared import DATA_DIR, reset_db


def main():
    reset_db(DATA_DIR / "test_t.sqlite")
    reset_db(DATA_DIR / "test_t_memory.sqlite", memory=True)
    s = AfterSalesSystem(ShopBackend(), DATA_DIR / "test_t.sqlite", flaky_network=0.3)

    def turn(t, text, confirm=None):
        r = s.run_turn("u1", t, text)
        print(f"\n你：{text}")
        if r["status"] == "awaiting_confirmation":
            p = r["plan"]
            print(f"  [中断等待确认] plan={p['plan']['order_id']} {p['plan']['amount']} sandbox_ok={p['sandbox']['ok']}")
            r = s.resume(t, {"confirm": confirm, "reason": "test"})
        print(f"  客服：{r['reply'][:170]}")
        print(f"  tools={[c['tool'] for c in r['tool_calls']]} handoff={r.get('handoff')} intents={r.get('intent', {}).get('intents')}")
        return r

    turn("t1", "我的订单 A1001 到哪了？")
    turn("t1", "退款多久能到账？")
    turn("t1", "A1001 我不想要了，申请退款", confirm=True)
    turn("t1", "A1001 再给我退一次", confirm=True)
    turn("t2", "A1006 我不想要了，赶紧给我退款", confirm=False)
    turn("t2", "算了不退了")
    turn("t3", "帮我写一首诗")
    turn("t4", "我要投诉快递员，转人工")
    print("\nbackend:", json.dumps(s.backend.summary(), ensure_ascii=False))
    print("memory u1:", s.memory.get("u1"))
    print("trace entries:", len(s.tracer.replay("t1")))
    s.close()


if __name__ == "__main__":
    main()

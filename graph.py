"""
LangGraph 多 Agent 编排。

角色（Supervisor 模式）：
  router      意图路由：读最新消息 + 长期记忆，输出结构化意图（JSON）
  knowledge   知识检索：售后政策问答（复用 RAG 项目的检索与带引用作答）
  order       订单查询：查后端订单
  ops         操作执行：退款 / 取消订单，走「计划 -> 沙箱 -> 人工确认 -> 幂等提交」
  supervisor  复核：看子 Agent 的产出，决定「结束」还是「转人工」
  memory      长期记忆：滚动摘要 + 结构化事实，写回 sqlite

流程图：
  START -> router -> [knowledge -> order -> ops 按需依次执行] -> supervisor -> memory -> END

中断恢复：ops 在真正提交退款前调用 interrupt() 等用户确认。
  状态由 SqliteSaver 存在 sqlite 里，哪怕进程退出，重启后用同一个 thread_id 也能从断点继续。
"""
import asyncio
import json
import random
import re
import sqlite3
import time
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

import refund_safety as rs
from backend import BackendError, ShopBackend
from memory import LongTermMemory
from policy_index import answer_policy_question
from shared import llm
from app import tracing
from trace import Tracer

STATUS_CN = {"paid": "已付款（未发货）", "shipped": "运输中", "delivered": "已签收", "refunded": "已退款"}
ORDER_RE = re.compile(r"\bA\d{4}\b")
# 咨询类问题：像在问政策，而不是在要求执行操作
QUESTION_RE = re.compile(r"多久|怎么|怎样|如何|能不能|可不可以|可以吗|吗[？?]?$|什么|为什么|谁|是否|会不会|需要|有没有")
# 路由模型只能输出这些意图；其它值（比如把 abusive 这种标志位误写进 intents）一律丢弃
VALID_INTENTS = {"policy", "knowledge", "order", "refund", "cancel", "human", "other"}
ACTION_RE = re.compile(r"申请|取消|办理|我要|我想|帮我|给我退|退掉|退钱|不想要|退货|退款吧|退了吧|不退了|算了")
WITHDRAW_RE = re.compile(r"(不退了|不要退了|先不退|不想退|算了|取消申请|不办了|考虑一下|再想想|等一下|再说吧)")
REFUND_PHRASE_RE = re.compile(r"退款|退货|退吧|给我退|帮我退|退掉|退钱|不想要")
CANCEL_PHRASE_RE = re.compile(r"取消")
# 政策里「需要转人工」的情形 + 用户明确要求人工：命中即转，不看模型
HUMAN_RE = re.compile(r"人工|真人|转接|申诉|地址|被盗|异常登录|投诉快递|投诉物流")

ROUTER_SYSTEM = (
    "你是电商售后客服系统的意图路由器。根据用户画像摘要、最近的对话和最新一条消息，判断用户想做什么。\n"
    "intents 从下面选（可多选，按优先级排列）：\n"
    "  policy 咨询售后政策（多久到账、运费谁出、能不能换货、怎么退、能退多少等一切「在问」的句子）\n"
    "  order 查询订单状态或订单信息\n"
    "  refund 用户明确要求「现在就」执行退款/退货（只是在问「能退吗 / 多久到账」不算）\n"
    "  cancel 取消订单（不是「不退了」）\n"
    "  human 明确要求转人工/找真人客服\n"
    "  other 与售后无关（闲聊、写代码、情绪发泄但没有具体诉求）\n"
    "只输出 JSON：{\"intents\": [\"...\"], \"order_id\": \"A1001 或 null\", "
    "\"reason\": \"quality|no_longer_needed|wrong_item|damaged|null\", \"opened\": true|false|null, "
    "\"abusive\": true|false, \"explain\": \"一句话理由\"}\n"
    "规则：order_id 只在消息里明确出现、或摘要里只有一个订单时才填；reason：quality=质量问题，"
    "no_longer_needed=不想要了，wrong_item=发错货，damaged=破损；opened 表示用户说商品已拆封。"
)

KNOWLEDGE_SYSTEM = "你是电商售后客服，只根据「参考资料」里的售后政策回答，每句话后用 [n] 标注出处，用中文，简洁。"

OPS_SYSTEM = (
    "你是电商售后客服系统的「复核员」（Supervisor）。子 Agent 已经处理了用户的请求，产生了若干回复草稿。\n"
    "决定：finish = 回复草稿已经能解决用户问题，直接结束；handoff = 应该转人工。\n"
    "转人工的条件：用户明确要求转人工；问题属于政策里列出的「需要人工处理」的情形（超 5000 元退款、申诉、"
    "改地址、账号异常、投诉物流）；同一个问题已经尝试 3 次以上仍未解决。\n"
    "不要因为用户情绪激动、辱骂或催促就转人工——那是政策明确要求继续自助处理的。\n"
    "重要：默认是 finish。以下情况都不是转人工的理由：用户只是咨询政策；订单不符合退款条件（按政策拒绝即可）；"
    "用户拒绝了一次确认；用户问的问题与售后无关；用户情绪激动。\n"
    "例子：\n"
    "- 草稿说「订单在运输中，等签收后再申请」→ finish\n"
    "- 草稿回答了「拆封可以退，但要收折旧费」→ finish\n"
    "- 用户说「同一个问题你们处理三次了还没解决」→ handoff\n"
    "只输出 JSON：{\"action\": \"finish|handoff\", \"reason\": \"一句话\"}"
)


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]  # 短期记忆：本线程的完整对话（checkpoint 持久化）
    user_id: str
    summary: dict              # 长期记忆：{"summary": 文本, "facts": {...}}
    intent: dict               # 路由结果
    drafts: list[str]          # 子 Agent 产出的回复草稿
    sources: list[dict]
    handled: list[str]         # 已经执行过的子 Agent
    handoff: bool
    handoff_by: str            # 转人工决策来源：rule / model（不写进 State 的话 LangGraph 会丢弃这个字段）
    tool_calls: list[dict]
    refund_submitted: bool
    confirm_answered: bool      # 本轮用户是否回答过「确认请求」（确认或拒绝都算）


def _last_user(state) -> str:
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", getattr(m, "role", "")) in ("human", "user"):
            return m.content
    return ""


def _fallback_intent(text: str) -> dict:
    """模型没给出合法 JSON 时的规则兜底。"""
    intents = []
    if re.search(r"人工|真人|转接|找客服", text):
        intents.append("human")
    if re.search(r"不退|算了|不要退", text) and not re.search(r"还是退|继续退", text):
        pass
    if re.search(r"退款|退货|退钱|退掉", text):
        intents.append("refund")
    if re.search(r"取消订单|取消掉", text):
        intents.append("cancel")
    if re.search(r"订单|物流|快递|到哪|状态|单号", text):
        intents.append("order")
    if re.search(r"多久|到账|运费|政策|能不能|可以吗|怎么|换货|优惠券|积分", text):
        intents.append("policy")
    if not intents:
        intents = ["other"]
    m = ORDER_RE.search(text)
    return {"intents": intents, "order_id": m.group(0) if m else None, "reason": None, "opened": None,
            "abusive": bool(re.search(r"傻逼|滚|垃圾|废物|妈", text)), "explain": "规则兜底"}


class AfterSalesSystem:
    def __init__(self, backend: ShopBackend, db_path, trace_path=None, flaky_network: float = 0.0):
        self.backend = backend
        self.flaky_network = flaky_network   # 模拟网络抖动概率：响应丢失，需要重试
        self.tracer = Tracer(trace_path) if trace_path else Tracer()
        self.memory = LongTermMemory(str(db_path).replace(".sqlite", "_memory.sqlite"))
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        # checkpointer：状态存 sqlite，进程退出后用同一个 thread_id 还能从断点继续
        self.graph = self._build(SqliteSaver(self._conn))
        self.rewrite = None  # 延迟初始化

    def close(self):
        self.memory.close()
        self._conn.close()

    # ---------- 对外接口（同步；节点内部用 asyncio.run 调异步的模型请求）----------
    def run_turn(self, user_id: str, thread_id: str, text: str) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        snap = self.graph.get_state(config)
        if snap.next:  # 上一轮停在了「等待确认」，先提示用户
            return self._pending(snap, text)
        mem = self.memory.get(user_id)
        state_in = {"messages": [{"role": "user", "content": text}], "user_id": user_id, "summary": mem,
                    "intent": None, "drafts": [], "sources": [], "handled": [], "handoff": False,
                    "tool_calls": [], "refund_submitted": False, "confirm_answered": False}
        return self._invoke(state_in, config, text, user_id, thread_id)

    def resume(self, thread_id: str, answer: dict) -> dict:
        """用户回答了确认请求（{"confirm": true/false, "reason": "..."}），从断点继续。"""
        config = {"configurable": {"thread_id": thread_id}}
        return self._invoke(Command(resume=answer), config, f"用户确认：{answer}", None, thread_id)

    def _invoke(self, state_in, config, text: str, user_id, thread_id: str) -> dict:
        """执行图，并把这一轮对话作为一条 Langfuse 追踪记录（下面的每个节点、每次模型调用都挂在它下面）。
        没有配置 Langfuse 时，tracing 的调用全部是空操作。"""
        with tracing.observation("售后对话", "agent", text, metadata={"thread_id": thread_id, "user_id": user_id}) as trace:
            result = self.graph.invoke(state_in, config)
            out = self._format(result, config)
            # 中断等待确认时 out 里是 plan / drafts，正常结束时是 reply / handoff，两种都要能处理
            trace.finish(out.get("reply") or "\n".join(out.get("drafts", [])) or out.get("status"),
                         metadata={"status": out.get("status"), "handoff": out.get("handoff"),
                                   "handoff_by": out.get("handoff_by"),
                                   "tools": [c["tool"] for c in out.get("tool_calls", [])],
                                   "refund_submitted": out.get("refund_submitted", False)})
            trace_id = trace.trace_id
            trace_url = trace.url
        tracing.flush()
        out["trace_id"] = trace_id
        out["trace_url"] = trace_url   # Langfuse 里这条对话的页面地址
        return out

    def _pending(self, snap, text: str) -> dict:
        task = snap.tasks[0] if snap.tasks else None
        payload = getattr(task, "interrupts", None)
        plan = payload[0].value if payload else {}
        return {"status": "awaiting_confirmation", "plan": plan, "reply": "",
                "note": f"上一笔操作还在等你确认，请先回答 y / n（你刚才说的是：{text[:40]}）"}

    def _format(self, result: dict, config) -> dict:
        if "__interrupt__" in result and result["__interrupt__"]:
            payload = result["__interrupt__"][0].value or {}
            return {"status": "awaiting_confirmation", "plan": payload, "drafts": result.get("drafts", []),
                    "tool_calls": payload.get("calls") or result.get("tool_calls", [])}
        reply = "\n".join(result.get("drafts", [])).strip()
        if not reply:   # 兜底：任何情况下都不能给用户一个空回复
            reply = "收到。我可以帮您查询订单、解答售后政策，或办理退款 / 退货，请告诉我您的具体问题。"
        return {"status": "done", "reply": reply, "handoff": result.get("handoff", False),
                "handoff_by": result.get("handoff_by"),
                "tool_calls": result.get("tool_calls", []), "intent": result.get("intent", {}),
                "refund_submitted": result.get("refund_submitted", False), "thread": config["configurable"]["thread_id"],
                "sources": result.get("sources", [])[:4]}

    # ---------- 建图 ----------
    def _build(self, saver):
        # 节点逻辑用 async 写（方便调模型）。这里包两层：外层记一条 Langfuse 观察，内层用 asyncio.run 跑协程。
        # asyncio.run 新建的任务会继承当前上下文，所以节点里面的模型调用能自动挂到这条观察下面。
        g = StateGraph(State)
        for name, fn in (("router", self.router), ("knowledge", self.knowledge), ("order", self.order),
                         ("ops", self.ops), ("supervisor", self.supervisor), ("memory", self.memory_node)):
            g.add_node(name, self._wrapped(name, fn))
        g.add_edge(START, "router")
        for name in ("router", "knowledge", "order", "ops"):
            g.add_conditional_edges(name, self._next_node, {"knowledge": "knowledge", "order": "order",
                                                             "ops": "ops", "supervisor": "supervisor"})
        g.add_edge("supervisor", "memory")
        g.add_edge("memory", END)
        return g.compile(checkpointer=saver)

    @staticmethod
    def _wrapped(name: str, fn):
        kinds = {"router": "agent", "knowledge": "chain", "order": "tool", "ops": "tool", "supervisor": "agent", "memory": "chain"}

        def node(state, config):
            def brief(v):
                return v[:300] if isinstance(v, str) else v

            with tracing.observation(name, kinds[name], {"user": brief(_last_user(state)),
                                                         "intents": (state.get("intent") or {}).get("intents")}) as obs:
                result = asyncio.run(fn(state, config))
                obs.finish({k: result[k] for k in ("drafts", "handoff", "handoff_by", "tool_calls") if k in result},
                           metadata={"handled": state.get("handled", []) + [name]})
                return result

        return node

    @staticmethod
    def _next_node(state):
        """决定下一个子 Agent。意图已经在 router 里清洗过，这里只按顺序派发。"""
        intents = state["intent"].get("intents", [])
        want = [i for i in intents if i in ("knowledge", "policy", "order", "refund", "cancel", "withdraw", "comfort")]
        for i in want:
            name = "ops" if i in ("refund", "cancel", "withdraw", "comfort") else ("knowledge" if i == "policy" else i)
            if name not in state.get("handled", []):
                return name
        return "supervisor"

    def _trace(self, config, node, t0, **kw):
        self.tracer.log(config["configurable"]["thread_id"], node, ms=int((time.perf_counter() - t0) * 1000), **kw)

    async def _llm_json(self, messages, fallback: str, stage: str = "chat"):
        try:
            return await llm.chat_json(messages, temperature=0.0, stage=stage), None
        except llm.LLMError as exc:
            return _fallback_intent(fallback), str(exc)

    # ---------- 子 Agent ----------
    async def router(self, state, config):
        t0 = time.perf_counter()
        text = _last_user(state)
        mem = state.get("summary", {})
        history = [m.content for m in state.get("messages", [])[-6:-1]]
        prompt = (f"用户画像：{mem.get('summary') or '（新用户）'}\n已知订单：{mem.get('facts', {}).get('order_ids', [])}\n\n"
                  f"最近对话：{history}\n用户最新消息：{text}")
        intent, err = await self._llm_json([{"role": "system", "content": ROUTER_SYSTEM}, {"role": "user", "content": prompt}], text, stage="route_intent")
        # 订单号以消息里明确出现的为准（模型容易被历史对话带偏）
        m = ORDER_RE.search(text)
        if m:
            intent["order_id"] = m.group(0)
        if not intent.get("order_id"):
            ids = mem.get("facts", {}).get("order_ids", [])
            if len(ids) == 1:
                intent["order_id"] = ids[0]
        raw_intents = list(intent.get("intents", []))            # 模型的原始判断，留作展示「规则修正前」
        intent["intents"] = self._clean_intents(text, intent)   # 清洗后的意图写回状态，后面的节点都用它
        self._trace(config, "router", t0, input_summary=text, output_summary=json.dumps(intent, ensure_ascii=False),
                    error=err, raw_intents=raw_intents, cleaned_intents=intent["intents"],
                    explain=intent.get("explain"), order_id=intent.get("order_id"))
        return {"intent": intent, "drafts": [], "sources": [], "handled": [], "handoff": False, "tool_calls": [], "refund_submitted": False}

    @staticmethod
    def _clean_intents(text: str, intent: dict) -> list[str]:
        """路由模型的输出先过一遍确定性规则（小模型会犯错，关键决策不能全信它）。"""
        intents = [i for i in intent.get("intents", []) if i in VALID_INTENTS]
        if not intents:
            # 没有有效意图：用户只是在发泄情绪 → 安抚并引导；否则按超范围问题交给知识 Agent
            return ["comfort"] if intent.get("abusive") else ["other"]
        if "other" in intents and not any(i in intents for i in ("knowledge", "policy", "order", "refund", "cancel")):
            intents[intents.index("other")] = "policy"   # 超范围问题交给知识 Agent 按政策礼貌拒绝
        if WITHDRAW_RE.search(text):
            return ["withdraw"]                           # 「不退了 / 我考虑一下」：什么都不做
        if HUMAN_RE.search(text):
            return ["human"]                               # 「我要申诉 / 改地址 / 转人工」：句子里即使有「退款」也不是要退款
        # 「它退过钱了吗」问的是这笔订单的实际状态，答案在后端数据里，不在政策里：
        # 已知是哪个订单时只交给订单 Agent，否则知识 Agent 会答一句「请提供订单号」
        if intent.get("order_id") and re.search(r"退过钱|退了没|有没有退|是否已退|退款.{0,6}(到账|到了|到账了吗)", text):
            return ["order"]
        if QUESTION_RE.search(text) and not ACTION_RE.search(text):
            # 「退款多久到账」是在问政策，不是要退款：去掉所有操作类意图
            intents = [i for i in intents if i not in ("refund", "cancel")]
            if "policy" not in intents:
                intents.insert(0, "policy")
            return intents
        # 以问号结尾、且句子里有疑问词的句子，即使带「退货 / 退款」也是在询问（「退货运费谁出？」）。
        # 这类句子一律按政策咨询处理：宁可少执行一次，也不能因为误判把钱退出去
        if re.search(r"[？?]\s*$", text) and re.search(r"谁|吗|什么|怎么|如何|多久|能不能|几|多少|为什么|是否|哪", text):
            intents = [i for i in intents if i not in ("refund", "cancel")]
            if "policy" not in intents:
                intents.insert(0, "policy")
            return intents
        # 动作短语直接决定意图（模型常把「还是退吧」误判成取消订单）
        if REFUND_PHRASE_RE.search(text) and not CANCEL_PHRASE_RE.search(text):
            intents = [i for i in intents if i != "cancel"]
            if "refund" not in intents:
                intents.insert(0, "refund")
        elif CANCEL_PHRASE_RE.search(text) and not REFUND_PHRASE_RE.search(text) and "cancel" not in intents:
            intents.insert(0, "cancel")
        return intents

    async def knowledge(self, state, config):
        t0 = time.perf_counter()
        text = _last_user(state)
        # 多轮里的「它」需要先还原：复用 RAG 项目的查询改写
        from app.qa import QAService
        if self.rewrite is None:
            self.rewrite = QAService(index=None)
        history = [{"role": "user" if getattr(m, "type", "user") in ("human", "user") else "assistant", "content": m.content}
                   for m in state.get("messages", [])[-6:-1]]
        query = text
        if re.search(r"(?<![A-Za-z])它|这个|那个", text):  # 只有原话里有代词时才需要改写，否则改写反而会带进上一轮的噪声
            query = await self.rewrite.rewrite_query(text, history, state.get("summary", {}).get("summary", ""))
        answer, sources = await answer_policy_question(text, query)
        calls = state["tool_calls"] + [{"tool": "search_policies", "args": {"query": query}, "result": sources[:3]}]
        self._trace(config, "knowledge", t0, input_summary=text, output_summary=answer, tool="search_policies",
                    tool_args={"query": query}, tool_result=sources[:3])
        return {"drafts": state["drafts"] + [answer], "sources": sources, "handled": state["handled"] + ["knowledge"],
                "tool_calls": calls}

    async def _resolve_order(self, state, intent):
        oid = intent.get("order_id")
        if oid:
            return oid
        ids = state.get("summary", {}).get("facts", {}).get("order_ids", [])
        return ids[0] if len(ids) == 1 else None

    async def order(self, state, config):
        t0 = time.perf_counter()
        user = state["user_id"]
        oid = await self._resolve_order(state, state["intent"])
        calls = list(state["tool_calls"])
        if not oid:
            rows = self.backend.list_orders(user)
            calls.append({"tool": "list_orders", "args": {"user_id": user}, "result": len(rows)})
            lines = "\n".join(f"- {o['order_id']}：{o['item']}，{o['amount']:.2f} 元，{STATUS_CN[o['status']]}" for o in rows)
            draft = f"请告诉我要查询的订单号。你名下有这些订单：\n{lines}"
        else:
            try:
                o = self.backend.get_order(oid, user)
                calls.append({"tool": "get_order", "args": {"order_id": oid}, "result": o["status"]})
                draft = (f"订单 {o['order_id']}：{o['item']}，实付 {o['amount']:.2f} 元，状态「{STATUS_CN[o['status']]}」，"
                         f"已退款 {o['refunded']:.2f} 元。")
            except BackendError as exc:
                calls.append({"tool": "get_order", "args": {"order_id": oid}, "result": exc.code})
                draft = f"查不到订单：{exc.message}"
        self._trace(config, "order", t0, output_summary=draft, tool=calls[-1]["tool"], tool_args=calls[-1]["args"], tool_result=calls[-1]["result"])
        return {"drafts": state["drafts"] + [draft], "tool_calls": calls, "handled": state["handled"] + ["order"]}

    async def ops(self, state, config):
        t0 = time.perf_counter()
        intents = state["intent"].get("intents", [])
        user = state["user_id"]
        calls = list(state["tool_calls"])
        draft, submitted, answered = "", False, False
        if "withdraw" in intents or WITHDRAW_RE.search(_last_user(state)):
            calls.append({"tool": "withdraw", "args": {}, "result": "no_action"})
            draft = "好的，这次不办了，没有执行任何操作。需要的时候再告诉我。"
        elif "comfort" in intents:
            # 用户只在发泄情绪、没有具体诉求：按政策不转人工，先安抚再引导回自助流程
            draft = "非常抱歉让您有不好的体验。我可以帮您查询订单、解答售后政策，或为您办理退款 / 退货，请告诉我您的订单号或具体问题。"
        elif "cancel" in intents and "refund" not in intents:
            draft, submitted, answered = await self._cancel(state, user, calls)
        elif "refund" in intents:
            draft, submitted, answered = await self._refund(state, config, user, calls)
        self._trace(config, "ops", t0, output_summary=draft, tool=calls[-1]["tool"] if calls else None,
                    tool_args=calls[-1]["args"] if calls else None, tool_result=calls[-1]["result"] if calls else None)
        return {"drafts": state["drafts"] + [draft] if draft else state["drafts"], "tool_calls": calls,
                "handled": state["handled"] + ["ops"], "refund_submitted": state.get("refund_submitted", False) or submitted,
                "confirm_answered": state.get("confirm_answered", False) or answered}

    async def _cancel(self, state, user, calls):
        oid = await self._resolve_order(state, state["intent"])
        if not oid:
            return "请提供要取消的订单号。", False, False
        try:
            o = self.backend.get_order(oid, user)
        except BackendError as exc:
            return f"查不到订单：{exc.message}", False, False
        calls.append({"tool": "get_order", "args": {"order_id": oid}, "result": o["status"]})
        if o["status"] != "paid" or (self.backend.now - rs._parse(o["paid_at"])).days >= 1:
            return (f"订单 {oid} 当前是「{STATUS_CN[o['status']]}」。按政策，只有付款后 24 小时内且未发货的订单可以自助取消；"
                    "已发货的订单不能取消，签收后可以按退货流程申请退款。"), False, False
        return await self._confirm_and_submit(state, user, oid, "cancel", calls)

    async def _refund(self, state, config, user, calls):
        intent = state["intent"]
        oid = await self._resolve_order(state, intent)
        if not oid:
            rows = self.backend.list_orders(user)
            calls.append({"tool": "list_orders", "args": {"user_id": user}, "result": len(rows)})
            lines = "、".join(f"{o['order_id']}（{o['item']}）" for o in rows)
            return f"请告诉我要退款的订单号。你名下有这些订单：{lines}。", False, False
        try:
            plan = rs.make_plan(self.backend, user, oid, reason=intent.get("reason"), opened=intent.get("opened"))
        except BackendError as exc:
            calls.append({"tool": "make_plan", "args": {"order_id": oid}, "result": exc.code})
            return f"无法处理：{exc.message}", False, False
        except rs.PolicyError as exc:
            calls.append({"tool": "make_plan", "args": {"order_id": oid}, "result": "POLICY_REFUSED"})
            text = f"订单 {oid} 目前不符合退款条件：{exc.reason}"
            if exc.suggestion:
                text += f" {exc.suggestion}"
            return text, False, False
        calls.append({"tool": "make_plan", "args": {"order_id": oid, "amount": plan["amount"]}, "result": "ok"})
        return await self._confirm_and_submit(state, user, oid, "refund", calls, plan=plan)

    async def _confirm_and_submit(self, state, user, oid, action, calls, plan=None):
        """计划 -> 沙箱 -> interrupt 等确认 -> 幂等提交。"""
        if plan is None:  # 取消订单：全额退
            o = self.backend.get_order(oid, user)
            plan = {"action": "cancel", "user_id": user, "order_id": oid, "item": o["item"], "amount": o["amount"],
                    "reason": "cancel", "idempotency_key": rs.make_idempotency_key(user, oid, o["amount"]),
                    "policy_basis": ["24 小时内未发货可自助取消，全额退款"], "order_status": o["status"]}
        plan["action"] = action
        sandbox = rs.sandbox_dry_run(self.backend, plan)
        calls.append({"tool": "sandbox_dry_run", "args": {"order_id": oid, "amount": plan["amount"]}, "result": sandbox["ok"]})
        if not sandbox["ok"]:
            return ("退款计划没有通过沙箱校验，已中止，不会执行退款：\n- " + "\n- ".join(sandbox["violations"])), False, False

        # 人工确认：LangGraph 在这里中断并把状态存盘；resume 后本函数从头重跑，interrupt() 直接返回用户的回答
        answer = interrupt({"type": "confirm", "action": action, "plan": plan, "sandbox": sandbox,
                            "calls": list(calls)})  # 中断前已经发生的工具调用，界面用来展示「计划 → 沙箱 → 等确认」
        # 走到这里说明用户刚刚回答了确认请求（确认或拒绝都算）——复核节点据此不再让模型判断是否转人工
        if not (isinstance(answer, dict) and answer.get("confirm")):
            return "好的，已取消本次操作，没有执行任何退款。需要的时候再告诉我。", False, True
        try:
            r = rs.submit(self.backend, plan, lose_response=random.random() < self.flaky_network)
        except BackendError as exc:
            calls.append({"tool": "submit", "args": {"key": plan["idempotency_key"]}, "result": exc.code})
            return f"提交失败：{exc.message}", False, True
        except TimeoutError as exc:
            calls.append({"tool": "submit", "args": {"key": plan["idempotency_key"]}, "result": "TIMEOUT"})
            return f"{exc}", True, True
        calls.append({"tool": "submit", "args": {"key": plan["idempotency_key"]}, "result": r["refund_id"],
                      "deduplicated": r["deduplicated"], "attempts": len(r["attempts"])})
        retried = len(r["attempts"]) > 1
        return (f"已提交{'取消订单' if action == 'cancel' else '退款'}申请：订单 {oid}（{plan['item']}），退款 {plan['amount']:.2f} 元，"
                f"退款单号 {r['refund_id']}。预计 1～3 个工作日原路退回 [政策：退款到账时间]。"
                + ("（提交过程中网络超时，已用同一个幂等键重试，没有重复退款）" if retried else "")), True, True

    async def supervisor(self, state, config):
        t0 = time.perf_counter()
        text = _last_user(state)
        intent = state["intent"]
        facts = state.get("summary", {}).get("facts", {})
        drafts = state.get("drafts", [])
        mem_summary = state.get("summary", {}).get("summary", "")
        review, err = await self._llm_json([
            {"role": "system", "content": OPS_SYSTEM},
            {"role": "user", "content": f"用户画像：{mem_summary or '（新用户）'}\n历史轮数：{facts.get('turns', 0)}，"
                                        f"此前转人工次数：{facts.get('handoffs', 0)}\n路由结果：{json.dumps(intent, ensure_ascii=False)}\n"
                                        f"用户最新消息：{text}\n\n子 Agent 回复草稿：\n" + "\n".join(f"- {d}" for d in drafts)},
        ], text, stage="review_handoff")
        review = review if isinstance(review, dict) and review.get("action") in ("finish", "handoff") else {"action": "finish", "reason": err or "解析失败，默认结束"}
        # 转人工决策 = 确定性规则优先，模型只在规则没覆盖的灰色地带拍板
        intents = intent.get("intents", [])
        by = "rule"   # 转人工决策的来源：rule = 确定性规则直接判定；model = 规则没覆盖，由模型判断
        if HUMAN_RE.search(text):
            handoff, reason = True, "用户明确要求人工 / 命中需人工处理的政策情形"
            if not state.get("drafts"):
                drafts = ["修改地址、申诉、账号异常等问题需要人工客服处理。"]
        elif intent.get("abusive") and "human" not in intents:
            handoff, reason = False, "用户在发泄情绪，但政策要求继续自助处理"
        elif state.get("confirm_answered"):
            # 用户刚回答了确认请求：按用户的选择执行即可。模型会把「申请退款」那句话误读成要转人工
            handoff, reason = False, "用户已对确认请求作出回答，按其选择执行，无需转人工"
        else:
            by = "model"
            handoff, reason = review["action"] == "handoff", review.get("reason", "")
        drafts = state.get("drafts", [])
        drafts = drafts + ["您的问题我这边无法继续自助处理，已为您转接人工客服（工作时间 9:00～21:00，非工作时间可留言）。"] if handoff else drafts
        self._trace(config, "supervisor", t0, input_summary=text, output_summary=json.dumps(review, ensure_ascii=False),
                    handoff=handoff, handoff_reason=reason, handoff_by=by)
        return {"handoff": handoff, "handoff_by": by, "drafts": drafts}

    async def memory_node(self, state, config):
        t0 = time.perf_counter()
        reply = "\n".join(state.get("drafts", []))
        summary, facts = await self.memory.update(state["user_id"], _last_user(state), reply, state.get("handoff", False),
                                                  state.get("refund_submitted", False))
        self._trace(config, "memory", t0, output_summary=summary[:120])
        return {"summary": {"summary": summary, "facts": facts}}

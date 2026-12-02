"""
双层记忆里的「长期记忆」：按用户存在 sqlite 里，跨对话保留。

  summary —— 到目前为止这位用户的情况，由两部分拼成：
               1) 事实部分：系统直接从对话里统计出来的（订单号、提交过几次退款、转过几次人工），不经过模型
               2) 描述部分：模型写的一句话，只描述用户的核心诉求和情绪
  facts   —— 结构化事实：用户提到过的订单号、申请过几次退款、转人工次数、对话轮数

为什么事实不让模型写：早期版本让模型「保留订单号、金额、已做过什么」，小模型会自己补细节——
用户只是问了一句「退款多久到账」，记忆里却出现「已提交退款申请」「订单号 910234」。
这些编出来的事实下一轮会作为用户画像喂给路由器，所以事实一律由代码统计，模型只负责它擅长的概括。

短期记忆（本轮对话的消息列表）由 LangGraph 的 checkpointer 保存，不在这里。
"""
import json
import re
import sqlite3
from pathlib import Path

from shared import llm

ORDER_RE = re.compile(r"\bA\d{4}\b")

SUMMARY_PROMPT = (
    "你是对话摘要器。根据「之前的描述」和「本轮对话」，用一句话概括这位售后用户的核心诉求和情绪状态。\n"
    "重点是用户自己说了什么：是在提问、要求办理、发泄情绪，还是改了主意；不要复述客服的回复。\n"
    "严格要求：\n"
    "1. 只能使用对话里明确出现的信息，不要推断或补充。\n"
    "2. 不要写订单号、金额、退款单号，也不要写「已提交退款」「已转人工」这类操作结果——这些由系统单独记录。\n"
    "3. 用户只是在提问时，必须写成「想了解……」，不能写成已经申请或已经办理。\n"
    "只输出这一句话，不要加标题。"
)


class LongTermMemory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS memory (user_id TEXT PRIMARY KEY, summary TEXT, note TEXT, facts TEXT)")
        # 旧版本的表没有 note 列（描述与事实混在 summary 里）；在这里补上，已有的数据文件不用删
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(memory)")}
        if "note" not in cols:
            self.conn.execute("ALTER TABLE memory ADD COLUMN note TEXT")
            self.conn.commit()

    def get(self, user_id: str) -> dict:
        row = self.conn.execute("SELECT summary, facts FROM memory WHERE user_id=?", (user_id,)).fetchone()
        if not row:
            return {"summary": "", "facts": {}}
        return {"summary": row[0] or "", "facts": json.loads(row[1] or "{}")}

    def put(self, user_id: str, summary: str, note: str, facts: dict):
        self.conn.execute(
            "INSERT INTO memory(user_id, summary, note, facts) VALUES(?,?,?,?) "
            "ON CONFLICT(user_id) DO UPDATE SET summary=excluded.summary, note=excluded.note, facts=excluded.facts",
            (user_id, summary, note, json.dumps(facts, ensure_ascii=False)),
        )
        self.conn.commit()

    @staticmethod
    def _facts_line(facts: dict) -> str:
        parts = []
        if facts.get("order_ids"):
            parts.append("用户提到过订单 " + "、".join(facts["order_ids"]))
        if facts.get("refunds_submitted"):
            parts.append(f"已为其提交退款 {facts['refunds_submitted']} 次")
        if facts.get("handoffs"):
            parts.append(f"已转人工 {facts['handoffs']} 次")
        return "；".join(parts)

    @staticmethod
    def _scrub(text: str) -> str:
        """描述部分不允许出现订单号或较长的数字（金额、单号）：出现就删掉，避免模型把编造的细节带进记忆。"""
        text = ORDER_RE.sub("", text)
        text = re.sub(r"\d{5,}", "", text)
        return re.sub(r"\s{2,}", " ", text).strip(" ，；,;")

    async def update(self, user_id: str, user_text: str, reply: str, handoff: bool, refund_submitted: bool):
        """每轮对话结束后调用：更新结构化事实，并重新生成描述。"""
        old = self.get(user_id)
        facts = dict(old["facts"])
        # 订单号只从用户自己的话里提取。客服的回复里经常列出全部订单，不能当成「用户提到过」
        facts["order_ids"] = sorted(set(facts.get("order_ids", [])) | set(ORDER_RE.findall(user_text)))
        facts["turns"] = int(facts.get("turns", 0)) + 1
        facts["handoffs"] = int(facts.get("handoffs", 0)) + (1 if handoff else 0)
        facts["refunds_submitted"] = int(facts.get("refunds_submitted", 0)) + (1 if refund_submitted else 0)

        try:
            note = self._scrub(await llm.chat_text([
                {"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": f"之前的描述：{old.get('note') or '（无）'}\n本轮对话：\n用户：{user_text}\n客服：{reply[:500]}\n\n更新后的描述："},
            ], stage="memory_summary"))
        except llm.LLMError:
            note = old.get("note", "")

        facts_line = self._facts_line(facts)
        summary = "；".join(x for x in (facts_line, note) if x)
        self.put(user_id, summary, note, facts)
        return summary, facts

    def close(self):
        self.conn.close()

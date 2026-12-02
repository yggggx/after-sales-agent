"""
售后政策知识库：把 policies.md 切块、向量化，检索时复用 RAG 项目的 KnowledgeIndex（双路召回 + 重排）。
索引存在 after-sales-agent/data/ 下，第一次运行时构建（几十个子块，几秒）。
"""
import asyncio

from shared import DATA_DIR, HERE, llm, settings
from app.chunker import chunk_document
from app.index import KnowledgeIndex

INDEX_PATH = DATA_DIR / "policies_index.json"
EMB_PATH = DATA_DIR / "policies_embeddings.npy"

_index: KnowledgeIndex | None = None


async def get_policy_index() -> KnowledgeIndex:
    global _index
    if _index is not None:
        return _index
    idx = KnowledgeIndex(index_path=INDEX_PATH, emb_path=EMB_PATH)
    if not idx.load():
        doc = {"id": "policy", "title": "售后政策", "url": (HERE / "policies.md").resolve().as_uri(),
               "text": (HERE / "policies.md").read_text("utf-8"), "kind": "doc", "sha": "policy"}
        await idx.build([doc], log=lambda _: None)
    _index = idx
    return idx


async def search_policies(question: str, k: int = 3) -> list[dict]:
    idx = await get_policy_index()
    hits, _ = await idx.retrieve(question)
    return hits[:k]


POLICY_ANSWER_SYSTEM = (
    "你是电商售后客服，只根据「参考资料」里的售后政策回答，用中文，简洁，每句话后用 [n] 标注出处。\n"
    "规则：\n"
    "1. 用户问题与售后无关、或属于政策里「客服不能做什么」的范围（写代码、写诗、闲聊、其他平台订单、额外赔偿等），"
    "礼貌拒绝并说明本客服只处理本平台的售后问题 [n]。\n"
    "2. 政策里确实没有答案的问题，如实说明暂时查不到政策，并提示可以转人工客服（工作时间 9:00～21:00）。\n"
    "3. 不要编造政策里没有的内容。"
)


async def answer_policy_question(question: str, query: str | None = None) -> tuple[str, list[dict]]:
    """知识检索子 Agent 的核心：检索政策 -> 带引用作答。返回 (回答, 来源)。"""
    hits = await search_policies(query or question)
    context = "\n\n".join(f"[{i}] 来源：{h['title']}\n{h['parent_text'][:800]}" for i, h in enumerate(hits, 1))
    text = await llm.chat_text([
        {"role": "system", "content": POLICY_ANSWER_SYSTEM},
        {"role": "user", "content": f"参考资料：\n{context}\n\n用户问题：{question}"},
    ], stage="answer_policy")
    return text.strip(), [{"title": h["title"], "score": h["score"]} for h in hits]

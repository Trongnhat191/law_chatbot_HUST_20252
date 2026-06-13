import sys
import os
sys.path.append("/app/src")
# sys.path.append("/app/src")

from langgraph.graph import StateGraph, END
from typing import TypedDict, List
import groq
import numpy as np
from openai import OpenAI

# Lazy imports (rag/ và neo4j_kg/ cần sys.path)
def _import_rag():
    from rag.query import query_article_hybrid
    return query_article_hybrid

def _import_entity_extractor():
    from memory.entity_extractor import extract_entities
    return extract_entities

def _import_memory_utils():
    from memory.topic_segmenter import segment_turns, label_segment
    from memory.memory_compressor import compress_turns, format_compressed_context
    return segment_turns, label_segment, compress_turns, format_compressed_context

# ─── config ───────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

groq_client = groq.Groq(api_key=GROQ_API_KEY)
nvidia_client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)


def encode_query(query: str):
    response = nvidia_client.embeddings.create(
        input=[query],
        model="baai/bge-m3",
        encoding_format="float",
        extra_body={"truncate": "NONE"}
    )
    return np.array(response.data[0].embedding)


# ─── state ────────────────────────────────────────────────
class GraphState(TypedDict):
    question: str
    session_id: str
    classification: str          # "law" | "general"
    context_text: str             # RAG results formatted as readable text
    answer: str


# ─── nodes ────────────────────────────────────────────────
CLASSIFY_PROMPT = """Bạn là bộ phân loại câu hỏi tiếng Việt.

Phân loại câu hỏi sau thành "law" hoặc "general".

- "law": câu hỏi liên quan đến pháp luật Việt Nam — hỏi về luật, nghị định, thông tư, điều khoản, mức phạt, thủ tục hành chính, quyền và nghĩa vụ pháp lý, vi phạm giao thông, hợp đồng, tranh chấp, xử phạt hành chính, hình sự, dân sự...
- "general": câu hỏi thông thường — chào hỏi, giới thiệu, kiến thức chung, khoa học, công nghệ, văn hóa, đời sống, toán học, lập trình, thể thao, ẩm thực, du lịch...

Chỉ trả lời "law" hoặc "general", KHÔNG thêm gì khác.

Câu hỏi: {question}
Phân loại:"""


LAW_SYSTEM_PROMPT = """Bạn là một trợ lý pháp lý chuyên nghiệp. Dựa vào các điều luật được cung cấp dưới đây, hãy trả lời câu hỏi của người dùng một cách chính xác và đầy đủ.

Nếu thông tin trong các điều luật không đủ để trả lời, hãy nói rõ là bạn không tìm thấy thông tin liên quan.

{history_section}
## Các điều luật liên quan:
{context}

## Câu hỏi của người dùng:
{question}

## Trả lời (bằng tiếng Việt, ngắn gọn, rõ ràng):"""


GENERAL_SYSTEM_PROMPT = """Bạn là một trợ lý AI thân thiện, hữu ích. Hãy trả lời câu hỏi của người dùng một cách tự nhiên và chính xác.

{history_section}
## Câu hỏi:
{question}

## Trả lời:"""


def build_history_section(turns: List) -> str:
    """Format paired turns into a history section for the prompt."""
    if not turns:
        return ""
    lines = ["## Lịch sử hội thoại:"]
    for user_msg, asst_msg in turns[-6:-1]:  # exclude current (last) turn, keep 5 previous
        lines.append(f"Người dùng: {user_msg}")
        lines.append(f"Hệ thống: {asst_msg}")
    return "\n".join(lines) + "\n\n"


def make_rag_node(memory, entity_memory, collection, bm25_fields, top_k, alpha):
    """Create the RAG search node with injected dependencies."""
    query_article_hybrid = _import_rag()
    extract_entities = _import_entity_extractor()
    segment_turns, label_segment, compress_turns, format_compressed_context = _import_memory_utils()

    def rag_node(state: GraphState) -> dict:
        question_lower = state["question"].lower()

        # entity memory: store and build context
        entity_memory.store_entities(state["session_id"], state["question"])
        current_entities = extract_entities(state["question"])
        has_doc_ref = any(e["type"] == "document_number" for e in current_entities)
        has_art_ref = any(e["type"] == "article_index" for e in current_entities)

        if not current_entities:
            # no explicit references → use memory/entity context to enrich query
            turns = memory.get_paired_turns(state["session_id"], limit=20)
            segments = segment_turns(turns)
            compressed = compress_turns(turns, max_important=8)
            conv_context = format_compressed_context(compressed)
            entity_context = entity_memory.build_context(state["session_id"], state["question"])

            seg_summary = ""
            if len(segments) > 1:
                current_seg = segments[-1] if segments else None
                if current_seg:
                    seg_summary = f"chủ đề hiện tại: {label_segment(current_seg)}"

            context_parts = [p for p in [conv_context, entity_context, seg_summary] if p]
            search_query = f"{' | '.join(context_parts)}\n{question_lower}" if context_parts else question_lower
            search_alpha = alpha
        else:
            search_query = question_lower
            search_alpha = alpha

        # encode + hybrid search
        encoded = encode_query(search_query)
        result = query_article_hybrid(collection, search_query, encoded, top_k, search_alpha, bm25_fields)

        # if explicit doc/article references, do refined BM25 search too
        if has_doc_ref or has_art_ref:
            ref_terms = [e["value"] for e in current_entities
                         if e["type"] in ("document_number", "article_index")]
            ref_query = " ".join(ref_terms)
            ref_result = query_article_hybrid(collection, ref_query, encoded, top_k, 0.0, ["note_content"])

            seen_ids = set()
            merged = []
            for r in ref_result.objects:
                rid = r.properties.get("article_id")
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    merged.append({"article_node": r.properties, "source": "ref"})
            for r in result.objects:
                rid = r.properties.get("article_id")
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    merged.append({"article_node": r.properties, "source": "semantic"})
            articles = merged[:top_k]
        else:
            articles = [{"article_node": r.properties} for r in result.objects]

        # format context text
        if not articles:
            context_text = "Không tìm thấy điều luật liên quan."
        else:
            lines = []
            for item in articles:
                props = item.get("article_node", {})
                content = props.get("content", "")
                if content:
                    lines.append(content)
            context_text = "\n\n".join(lines) if lines else "Không tìm thấy nội dung phù hợp."

        return {"context_text": context_text}

    return rag_node


def make_generate_node(memory):
    """Create the answer generation node with injected dependencies."""

    def generate_node(state: GraphState) -> dict:
        # get conversation history from Neo4j memory
        turns = memory.get_paired_turns(state["session_id"], limit=20)
        history_section = build_history_section(turns)

        if state["classification"] == "law":
            prompt = LAW_SYSTEM_PROMPT.format(
                history_section=history_section,
                context=state["context_text"],
                question=state["question"],
            )
        else:
            prompt = GENERAL_SYSTEM_PROMPT.format(
                history_section=history_section,
                question=state["question"],
            )

        resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1024,
        )
        answer = resp.choices[0].message.content
        return {"answer": answer}

    return generate_node


def build_workflow(memory, entity_memory, collection, bm25_fields, top_k=10, alpha=0.7):
    """Build and compile the LangGraph workflow.

    Returns a compiled graph callable that accepts a GraphState dict.
    """
    rag_node = make_rag_node(memory, entity_memory, collection, bm25_fields, top_k, alpha)
    generate_node = make_generate_node(memory)

    def classify_node(state: GraphState) -> dict:
        prompt = CLASSIFY_PROMPT.format(question=state["question"])
        resp = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=256,
        )
        classification = resp.choices[0].message.content.strip().lower()
        print(f"Classification result: '{classification}'")
        if classification not in ("law", "general"):
            classification = "law"
        return {"classification": classification}

    def route_node(state: GraphState) -> str:
        return "rag" if state["classification"] == "law" else "generate"

    # ── build graph ──────────────────────────────────────
    workflow = StateGraph(GraphState)

    workflow.add_node("classify", classify_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("classify")
    workflow.add_conditional_edges(
        "classify",
        route_node,
        {"rag": "rag", "generate": "generate"},
    )
    workflow.add_edge("rag", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()

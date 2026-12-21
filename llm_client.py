# llm_client.py
"""RAGの例（support_rag.py, graph_rag.py, report_rag.py）に共通の、モデルの呼び出し"""
import anthropic

from benchmark import COMPLETE_STOP_REASONS, UnusableResponseError

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4096


def generate_text(client: anthropic.Anthropic, system: str, prompt: str) -> str:
    """モデルを1回呼び出し、回答の本文を返す

    APIエラーは anthropic.APIError、空の回答や途中で切れた回答、拒否は
    UnusableResponseError になる。
    """
    message = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": prompt}]
    )
    text = "".join(b.text for b in message.content if b.type == "text").strip()
    if not text or message.stop_reason not in COMPLETE_STOP_REASONS:
        raise UnusableResponseError(message.stop_reason, text, message.usage)
    return text

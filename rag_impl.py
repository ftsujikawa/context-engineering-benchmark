from functools import lru_cache
from typing import Any, List

from benchmark import contains_term


@lru_cache(maxsize=1)
def _load_embedding_model() -> Any:
    """埋め込みモデルを初回だけ読み込む（rag_system.pyと同じモデルと版）"""
    from sentence_transformers import SentenceTransformer

    from rag_system import EMBEDDING_MODEL, EMBEDDING_REVISION
    return SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION)


def _validate_text(name: str, text: str) -> None:
    """APIエラーの結果ではresponseがNoneになるため、事前に検出する"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{name} must be a non-empty string, got {text!r}")


def _match_ratio(response: str, terms: List[str]) -> float:
    """termsのうち、responseに含まれるものの割合（0〜1）"""
    _validate_text("response", response)
    if not isinstance(terms, (list, tuple)) or not terms:
        raise ValueError("terms must be a non-empty list of strings")
    if not all(isinstance(term, str) and term.strip() for term in terms):
        raise ValueError("terms must contain only non-empty strings")
    matches = sum(1 for term in terms if contains_term(response, term))
    return matches / len(terms)


class EvaluationMetrics:
    @staticmethod
    def semantic_similarity(response: str, expected: str) -> float:
        """セマンティック類似度（話題の近さの目安。正しさの指標ではない）

        数値の誤りや否定があっても高い値になる。正しさはfact_accuracyで確認する。
        """
        _validate_text("response", response)
        _validate_text("expected", expected)
        from rag_system import QUERY_PREFIX
        # 文書検索ではなく文同士の比較なので、両方に同じ接頭辞を付ける
        texts = [QUERY_PREFIX + response, QUERY_PREFIX + expected]
        model = _load_embedding_model()
        # 上限を超えた部分は黙って無視されるため、比較せずに止める
        longest = max(len(ids) for ids in model.tokenizer(texts, verbose=False)["input_ids"])
        if longest > model.max_seq_length:
            raise ValueError(
                f"text too long to compare: {longest} tokens "
                f"(limit {model.max_seq_length})"
            )
        response_emb, expected_emb = model.encode(texts, normalize_embeddings=True)
        # 長さ1に正規化済みなので、内積がコサイン類似度になる
        return float(response_emb @ expected_emb)

    @staticmethod
    def fact_accuracy(response: str, facts: List[str]) -> float:
        """事実精度（簡易版）"""
        return _match_ratio(response, facts)

    @staticmethod
    def response_completeness(response: str, required_elements: List[str]) -> float:
        """回答完全性（簡易版: 要素名の文字列が含まれるかだけを見る）

        「構文」という語を使わずに構文を説明した回答は加点されず、
        「例外」は「例」に一致する。内容が揃っているかの判定には使えない。
        """
        return _match_ratio(response, required_elements)

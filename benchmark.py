import copy

import anthropic
import pandas as pd
import numpy as np
from collections import Counter
from typing import List, Dict, Any
import time
import json
import unicodedata

NGRAM_SIZE = 2
MAX_TOKENS = 4096
# これ以外（max_tokens, refusal など）は回答が完結していないので採点しない
COMPLETE_STOP_REASONS = ("end_turn", "stop_sequence")
RAG_PROMPT_TEMPLATE = (
    "以下の文書を参考にして、質問に回答してください。\n\n"
    "{context}\n\n質問: {prompt}"
)


class UnusableResponseError(Exception):
    """応答が空、途中で切れた、または拒否されたため採点できない"""

    def __init__(self, stop_reason: Any, text: str):
        super().__init__(f"unusable response (stop_reason={stop_reason})")
        self.text = text


def normalize_text(text: str) -> str:
    """全角/半角と大文字/小文字の違いを吸収する"""
    return unicodedata.normalize("NFKC", text).lower()


class ContextEngineeringBenchmark:
    def __init__(self, api_key: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        # 1件ごとに追記するので、実行が中断してもここに途中結果が残る
        self.results = []

    def run_zero_context_test(self, model: str, test_cases: List[Dict]) -> List[Dict]:
        """ゼロコンテキストでのベースライン測定"""
        test_cases = self._validate_test_cases(test_cases)
        results = []
        for case in test_cases:
            outcome = self._run_case(model, case, context="")
            result = {
                'model': model,
                'context_type': 'zero',
                'prompt_id': case['id'],
                **outcome,
                'expected': case['expected']
            }
            results.append(result)
            self.results.append(copy.deepcopy(result))
        return results

    def run_rag_test(self, model: str, test_cases: List[Dict],
                     knowledge_base: List[str]) -> List[Dict]:
        """RAG適用での測定"""
        test_cases = self._validate_test_cases(test_cases)
        self._validate_knowledge_base(knowledge_base)
        # ベクトルデータベース構築
        vector_db = self._build_vector_db(knowledge_base)
        results = []
        for case in test_cases:
            # 関連文書の検索
            relevant_docs = self._search_relevant_docs(
                vector_db, case['prompt'], top_k=3
            )
            if not relevant_docs:
                print(f"Warning: no relevant docs (prompt_id={case['id']}); "
                      "sent without context")
            # コンテキスト構築
            context = self._build_context(relevant_docs)
            outcome = self._run_case(model, case, context=context)
            result = {
                'model': model,
                'context_type': 'rag',
                'prompt_id': case['id'],
                **outcome,
                'context_length': len(context.split()),
                'relevant_docs': len(relevant_docs)
            }
            results.append(result)
            self.results.append(copy.deepcopy(result))
        return results

    def _run_case(self, model: str, case: Dict, context: str) -> Dict[str, Any]:
        """1件を実行して採点する。

        呼び出しに失敗した場合は score を None にし、0点の回答と区別する。
        """
        try:
            response = self._call_model(
                model=model, prompt=case['prompt'], context=context
            )
        except UnusableResponseError as e:
            print(f"Response not scored (prompt_id={case['id']}): {e}")
            return {'response': e.text, 'score': None, 'error': str(e)}
        except anthropic.APIError as e:
            print(f"API call failed (prompt_id={case['id']}): {e}")
            return {'response': None, 'score': None, 'error': str(e)}
        score = self._evaluate_response(response, case['expected'])
        return {'response': response, 'score': score, 'error': None}

    def _call_model(self, model: str, prompt: str, context: str) -> str:
        """モデル呼び出し（失敗時は例外を送出）"""
        full_prompt = (
            RAG_PROMPT_TEMPLATE.format(context=context, prompt=prompt)
            if context else prompt
        )
        message = self.client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": full_prompt}]
        )
        text = "".join(
            block.text for block in message.content if block.type == "text"
        )
        if not text or message.stop_reason not in COMPLETE_STOP_REASONS:
            raise UnusableResponseError(message.stop_reason, text)
        return text

    def _validate_test_cases(self, test_cases: List[Dict]) -> List[Dict]:
        """API料金が発生する前に、採点できないケースを検出する"""
        cases = list(test_cases)  # ジェネレータも受け付ける
        for index, case in enumerate(cases):
            if not isinstance(case, dict):
                raise ValueError(f"test case #{index}: must be a dict")
            missing = [k for k in ('id', 'prompt', 'expected') if k not in case]
            if missing:
                raise ValueError(f"test case #{index}: missing keys {missing}")
            if not isinstance(case['prompt'], str) or not case['prompt'].strip():
                raise ValueError(
                    f"test case {case['id']!r}: prompt must be a non-empty string"
                )
            if not isinstance(case['expected'], dict):
                raise ValueError(f"test case {case['id']!r}: expected must be a dict")
            keywords = case['expected'].get('keywords')
            if not isinstance(keywords, (list, tuple)) or not keywords:
                raise ValueError(
                    f"test case {case['id']!r}: "
                    "expected['keywords'] must be a non-empty list"
                )
            if not all(isinstance(kw, str) and kw.strip() for kw in keywords):
                raise ValueError(
                    f"test case {case['id']!r}: keywords must be non-empty strings"
                )
        return cases

    def _validate_knowledge_base(self, knowledge_base: List[str]) -> None:
        """文字列を直接渡すと1文字ずつ文書扱いになるため、事前に検出する"""
        if not isinstance(knowledge_base, (list, tuple)) or not knowledge_base:
            raise ValueError("knowledge_base must be a non-empty list of strings")
        if not all(isinstance(doc, str) and doc.strip() for doc in knowledge_base):
            raise ValueError("knowledge_base must contain only non-empty strings")

    def _evaluate_response(self, response: str, expected: Dict) -> float:
        """レスポンス評価（カスタマイズ可能）"""
        # 簡単な例: キーワード一致ベースのスコア
        keywords = expected['keywords']
        normalized = normalize_text(response)
        matches = sum(1 for kw in keywords if normalize_text(kw) in normalized)
        return matches / len(keywords)

    def _build_vector_db(self, knowledge_base: List[str]) -> Dict[str, Any]:
        """文字n-gramのTF-IDFベクトルを構築する（日本語でも分かち書き不要）"""
        doc_counts = [self._count_ngrams(doc) for doc in knowledge_base]
        doc_freq = Counter(gram for counts in doc_counts for gram in counts)
        vocabulary = {gram: i for i, gram in enumerate(doc_freq)}
        frequencies = np.array(list(doc_freq.values()), dtype=float)
        idf = np.log((1 + len(knowledge_base)) / (1 + frequencies)) + 1
        vectors = [self._vectorize(c, vocabulary, idf) for c in doc_counts]
        return {
            'documents': list(knowledge_base),
            'vocabulary': vocabulary,
            'idf': idf,
            'vectors': np.array(vectors).reshape(len(knowledge_base), len(vocabulary))
        }

    def _search_relevant_docs(self, vector_db: Dict[str, Any], query: str,
                              top_k: int = 3) -> List[str]:
        """コサイン類似度の高い順に最大top_k件を返す（類似度0の文書は除く）"""
        query_vector = self._vectorize(
            self._count_ngrams(query), vector_db['vocabulary'], vector_db['idf']
        )
        similarities = vector_db['vectors'] @ query_vector
        ranking = np.argsort(-similarities, kind='stable')[:top_k]
        return [vector_db['documents'][i] for i in ranking if similarities[i] > 0]

    def _build_context(self, relevant_docs: List[str]) -> str:
        """検索結果を1つのコンテキスト文字列にまとめる"""
        return "\n\n".join(
            f"[文書{i}]\n{doc}" for i, doc in enumerate(relevant_docs, start=1)
        )

    @staticmethod
    def _count_ngrams(text: str) -> Counter:
        normalized = " ".join(normalize_text(text).split())
        return Counter(
            normalized[i:i + NGRAM_SIZE]
            for i in range(len(normalized) - NGRAM_SIZE + 1)
        )

    @staticmethod
    def _vectorize(counts: Counter, vocabulary: Dict[str, int],
                   idf: np.ndarray) -> np.ndarray:
        """長さ1に正規化したTF-IDFベクトル（語彙外のn-gramは無視）"""
        tf = np.zeros(len(vocabulary))
        for gram, count in counts.items():
            if gram in vocabulary:
                tf[vocabulary[gram]] = count
        weighted = tf * idf
        norm = np.linalg.norm(weighted)
        return weighted / norm if norm > 0 else weighted

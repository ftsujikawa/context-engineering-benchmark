import copy
import re
import time
import unicodedata
import uuid
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING

import anthropic

if TYPE_CHECKING:  # 監視を使わない人にpsutilを要求しないよう、実行時には読み込まない
    from monitoring import ExperimentMonitor

MAX_TOKENS = 4096
# これ以外（max_tokens, refusal など）は回答が完結していないので採点しない
COMPLETE_STOP_REASONS = ("end_turn", "stop_sequence")
RAG_PROMPT_TEMPLATE = (
    "以下の文書を参考にして、質問に回答してください。\n\n"
    "{context}\n\n質問: {prompt}"
)
# 「38,000」のように、数字の後に3桁区切りで続くカンマ
THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


class UnusableResponseError(Exception):
    """応答が空、途中で切れた、または拒否されたため採点できない"""

    def __init__(self, stop_reason: Any, text: str, usage: Any):
        super().__init__(f"unusable response (stop_reason={stop_reason})")
        self.text = text
        self.usage = usage


def normalize_text(text: str) -> str:
    """全角/半角、大文字/小文字、数値の桁区切りの違いを吸収する"""
    normalized = unicodedata.normalize("NFKC", text).lower()
    return THOUSANDS_SEPARATOR.sub("", normalized)


def contains_term(text: str, term: str) -> bool:
    """表記の違いを吸収して、textにtermが含まれるかを調べる

    termの端が数字なら、別の数値の一部（「137日」の中の「37日」など）には
    一致させない。
    """
    normalized_term = normalize_text(term)
    pattern = re.escape(normalized_term)
    if normalized_term[:1].isdigit():
        pattern = r"(?<!\d)(?<!\d\.)" + pattern
    if normalized_term[-1:].isdigit():
        pattern += r"(?!\d)(?!\.\d)"
    return re.search(pattern, normalize_text(text)) is not None


class ContextEngineeringBenchmark:
    def __init__(self, api_key: str, monitor: Optional["ExperimentMonitor"] = None):
        self.client = anthropic.Anthropic(api_key=api_key)
        # 開始と終了（start_experiment / finish_experiment）は呼び出し側が行う
        self.monitor = monitor
        # 1件ごとに追記するので、実行が中断してもここに途中結果が残る
        self.results = []
        # 埋め込みモデルの読み込みは重いので、RAG測定で初めて必要になるまで遅らせる
        self._rag_system = None
        # chromadbの領域はプロセス内で共有されるため、他のインスタンスと名前を分ける
        self._collection_name = f"benchmark-{uuid.uuid4().hex}"

    def run_zero_context_test(self, model: str, test_cases: List[Dict]) -> List[Dict]:
        """ゼロコンテキストでのベースライン測定"""
        test_cases = self._validate_test_cases(test_cases)
        return [self._run_zero_case(model, case) for case in test_cases]

    def run_rag_test(self, model: str, test_cases: List[Dict],
                     knowledge_base: List[str], top_k: int = 3) -> List[Dict]:
        """RAG適用での測定（top_k: 1問あたりに渡す文書の最大数）"""
        test_cases = self._validate_test_cases(test_cases)
        retrieved = self._retrieve_documents(test_cases, knowledge_base, top_k)
        return [
            self._run_rag_case(model, case, scored_docs)
            for case, scored_docs in zip(test_cases, retrieved)
        ]

    def _retrieve_documents(self, test_cases: List[Dict], knowledge_base: List[str],
                            top_k: int) -> List[List[Tuple[str, float]]]:
        """文書データベースを作り、各ケースの関連文書を検索する

        データベースを作り直すので、複数のスレッドから同時に呼び出さないこと。
        """
        rag_system = self._get_rag_system(knowledge_base)
        rag_system.build_knowledge_base(knowledge_base, self._collection_name)
        return [
            rag_system.search_with_scores(case['prompt'], top_k=top_k)
            for case in test_cases
        ]

    def _run_zero_case(self, model: str, case: Dict) -> Dict[str, Any]:
        """コンテキストなしで1件を測定する（並列に呼び出せる）"""
        return self._record({
            'model': model,
            'context_type': 'zero',
            'prompt_id': case['id'],
            **self._run_case(model, case, context=""),
            'expected': case['expected']
        })

    def _run_rag_case(self, model: str, case: Dict,
                      scored_docs: List[Tuple[str, float]]) -> Dict[str, Any]:
        """検索済みの文書を渡して1件を測定する（並列に呼び出せる）"""
        relevant_docs = [doc for doc, _ in scored_docs]
        context = self._build_context(relevant_docs)
        return self._record({
            'model': model,
            'context_type': 'rag',
            'prompt_id': case['id'],
            **self._run_case(model, case, context=context),
            'context_length': len(context.split()),
            'relevant_docs': len(relevant_docs),
            # 無関係な質問にも必ず文書が返るため、検索の失敗はこの値の低さで探す
            'top_similarity': scored_docs[0][1]
        })

    def _record(self, result: Dict[str, Any]) -> Dict[str, Any]:
        self.results.append(copy.deepcopy(result))
        return result

    def _run_case(self, model: str, case: Dict, context: str) -> Dict[str, Any]:
        """1件を実行して採点し、監視があれば応答時間（SDKの再試行を含む）と成否を記録する"""
        started = time.perf_counter()
        outcome = self._call_and_score(model, case, context)
        if self.monitor is not None:
            error = outcome['error']
            self.monitor.log_api_call(
                model, error is None, time.perf_counter() - started,
                error=f"prompt_id={case['id']}: {error}" if error is not None else None
            )
        return outcome

    def _call_and_score(self, model: str, case: Dict, context: str) -> Dict[str, Any]:
        """1件を実行して採点する。

        呼び出しに失敗した場合は score を None にし、0点の回答と区別する。
        """
        try:
            response, usage = self._call_model(
                model=model, prompt=case['prompt'], context=context
            )
        except UnusableResponseError as e:
            print(f"Response not scored (prompt_id={case['id']}): {e}")
            return {
                'response': e.text, 'score': None, 'error': str(e),
                **self._token_counts(e.usage)
            }
        except anthropic.APIError as e:
            print(f"API call failed (prompt_id={case['id']}): {e}")
            return {
                'response': None, 'score': None, 'error': str(e),
                'input_tokens': None, 'output_tokens': None
            }
        score = self._evaluate_response(response, case['expected'])
        return {
            'response': response, 'score': score, 'error': None,
            **self._token_counts(usage)
        }

    @staticmethod
    def _token_counts(usage: Any) -> Dict[str, int]:
        """APIが返した実際のトークン数（output_tokensは思考の分も含む）"""
        return {
            'input_tokens': usage.input_tokens,
            'output_tokens': usage.output_tokens
        }

    def _call_model(self, model: str, prompt: str, context: str) -> Tuple[str, Any]:
        """モデルを呼び出し、(回答, usage)を返す（失敗時は例外を送出）"""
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
            raise UnusableResponseError(message.stop_reason, text, message.usage)
        return text, message.usage

    def _validate_test_cases(self, test_cases: List[Dict]) -> List[Dict]:
        """API料金が発生する前に、採点できないケースや監視の開始忘れを検出する"""
        if self.monitor is not None and self.monitor.start_time is None:
            raise RuntimeError("monitor.start_experiment() must be called first")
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

    def _evaluate_response(self, response: str, expected: Dict) -> float:
        """レスポンス評価（カスタマイズ可能）"""
        # 簡単な例: キーワード一致ベースのスコア
        keywords = expected['keywords']
        matches = sum(1 for kw in keywords if contains_term(response, kw))
        return matches / len(keywords)

    def _build_context(self, relevant_docs: List[str]) -> str:
        """検索結果を1つのコンテキスト文字列にまとめる"""
        return "\n\n".join(
            f"[文書{i}]\n{doc}" for i, doc in enumerate(relevant_docs, start=1)
        )

    def _get_rag_system(self, knowledge_base: List[str]) -> Any:
        from rag_system import RAGSystem
        # モデルの読み込み（初回はダウンロード）の前に、入力の誤りを検出する
        RAGSystem.validate_documents(knowledge_base)
        if self._rag_system is None:
            self._rag_system = RAGSystem()
        return self._rag_system

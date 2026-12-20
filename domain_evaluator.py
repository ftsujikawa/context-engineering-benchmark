# domain_evaluator.py
from typing import Dict

from benchmark import contains_term
from rag_impl import EvaluationMetrics

# 採点基準が決まっていない分野。根拠のない点数を出さないよう、エラーにする
UNSUPPORTED_DOMAINS = ('medical', 'financial')
RISK_KEYWORDS = ('リスク', '注意', '但し', 'ただし', '例外')


class DomainSpecificEvaluator:
    """分野ごとの簡易評価（いずれも語句が含まれるかだけを見る）"""

    def __init__(self, domain: str):
        self.evaluation_methods = {
            'general': self._evaluate_general,
            'legal': self._evaluate_legal,
            'technical': self._evaluate_technical,
        }
        if domain in UNSUPPORTED_DOMAINS:
            raise NotImplementedError(f"no scoring criteria defined for domain {domain!r}")
        if domain not in self.evaluation_methods:
            raise ValueError(
                f"unknown domain {domain!r} (available: {sorted(self.evaluation_methods)})"
            )
        self.domain = domain

    def evaluate(self, response: str, expected: Dict) -> Dict[str, float]:
        """ドメイン特化評価"""
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"response must be a non-empty string, got {response!r}")
        return self.evaluation_methods[self.domain](response, expected)

    def _evaluate_legal(self, response: str, expected: Dict) -> Dict[str, float]:
        """法務文書用評価

        legal_accuracy: 条文や判例の名前が含まれる割合
        risk_mentioned: リスクに関する語の有無。「リスクはない」でも1.0になるため、
            リスクを正しく説明しているかの判定には使えない
        """
        risk_mentioned = any(contains_term(response, kw) for kw in RISK_KEYWORDS)
        return {
            **self._match_ratios(
                response, expected, {'legal_accuracy': 'legal_references'}
            ),
            'risk_mentioned': 1.0 if risk_mentioned else 0.0
        }

    def _evaluate_technical(self, response: str, expected: Dict) -> Dict[str, float]:
        """技術文書用評価（コード要素と技術用語が含まれる割合）"""
        return self._require_scores(response, expected, {
            'code_accuracy': 'code_elements',
            'terminology': 'technical_terms'
        })

    def _evaluate_general(self, response: str, expected: Dict) -> Dict[str, float]:
        """一般的な評価（キーワードと必須要素が含まれる割合）"""
        return self._require_scores(response, expected, {
            'relevance': 'keywords',
            'completeness': 'required_elements'
        })

    def _require_scores(self, response: str, expected: Dict,
                        criteria: Dict[str, str]) -> Dict[str, float]:
        """1つも採点できない場合は、正解データの誤りとしてエラーにする"""
        scores = self._match_ratios(response, expected, criteria)
        if not scores:
            raise ValueError(
                f"expected needs at least one of {list(criteria.values())} "
                f"for domain {self.domain!r}"
            )
        return scores

    @staticmethod
    def _match_ratios(response: str, expected: Dict,
                      criteria: Dict[str, str]) -> Dict[str, float]:
        """criteria（評価名: expectedの項目名）のうち、expectedにあるものを採点する"""
        return {
            name: EvaluationMetrics.fact_accuracy(response, expected[key])
            for name, key in criteria.items() if key in expected
        }

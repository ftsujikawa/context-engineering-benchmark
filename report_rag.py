# report_rag.py
"""データからレポートを作るRAG（code/ch06-rag_block11.py の流れを、動く形にした例）

データの絞り込み → 集計 → 似た構成のひな形の検索 → 文章化 → 数字の検証
"""
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import anthropic
import pandas as pd
from dotenv import load_dotenv

from benchmark import COMPLETE_STOP_REASONS, UnusableResponseError, normalize_text
from rag_system import RAGSystem

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4096
COUNT_COLUMNS = {"completed": "完了件数", "late": "遅延件数", "cancelled": "取消件数"}
MONTH_PATTERN = re.compile(r"\d{4}-(0[1-9]|1[0-2])")
NUMBER_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(件|%|ポイント|年|月)?")
REPORT_SYSTEM_PROMPT = (
    "あなたは配達事業の分析担当です。<facts>の計算済みの値だけを使い、"
    "<template>の構成に沿って、日本語の短いレポートを書いてください。"
    "数値は<facts>の表記のまま書き、新しい計算、概数への言い換え、漢数字は使わないでください。"
    "<facts>にない数値、原因、対策は書かないでください。見出しや箇条書きに番号を付けないでください。"
)

# 架空の配達実績
DELIVERY_DATA = pd.DataFrame(
    [
        ("2026-09", "東京", 11820, 402, 236), ("2026-09", "大阪", 7350, 191, 140),
        ("2026-10", "東京", 12140, 449, 231), ("2026-10", "大阪", 7610, 183, 152),
        ("2026-11", "東京", 12980, 363, 260), ("2026-11", "大阪", 7480, 247, 157),
    ],
    columns=["month", "region", *COUNT_COLUMNS],
)
# 過去の値が今回のレポートに混ざらないよう、ひな形には数字を入れない
REPORT_TEMPLATES = [
    "月次の実績報告: 全体の件数と前月からの変化をまとめる。構成は、概要、件数の推移、注意点。",
    "遅延の状況報告: 配達の遅れや品質を確認する。構成は、結論、遅延率と前月からの変化、件数の内訳。",
    "取消の状況報告: 注文の取り消しやキャンセルを確認する。構成は、結論、取消率と前月からの変化、件数の内訳。",
]


@dataclass(frozen=True)
class ReportRequest:
    theme: str  # 知りたいこと。ひな形の検索にも使う
    month: str  # "2026-11" の形式
    region: Optional[str] = None  # 省略時は全地域の合計


@dataclass(frozen=True)
class Report:
    """unverified_numbers: 計算済みの値と一致しない、確認が必要な数字"""
    text: str
    facts: str
    template: str
    unverified_numbers: List[str]


def extract_numbers(text: str) -> Set[Tuple[float, str]]:
    """文章中の (数値, 単位) を取り出す（桁区切りや全角/半角の違いは吸収する）"""
    return {
        (float(number), unit)
        for number, unit in NUMBER_PATTERN.findall(normalize_text(text))
    }


def find_unverified_numbers(text: str, facts: str) -> List[str]:
    """factsにない数字を返す（増減の向きや、どの項目の値かまでは検証しない）"""
    unknown = extract_numbers(text) - extract_numbers(facts)
    return [f"{number:g}{unit}" for number, unit in sorted(unknown)]


def format_month(month: str) -> str:
    year, month_number = month.split("-")
    return f"{year}年{int(month_number)}月"


def describe_change(change: float, unit: str) -> str:
    """符号の読み違いを防ぐため、増減を言葉で書く"""
    rounded = round(change, 1)
    if rounded == 0:
        return "横ばい"
    return f"{abs(rounded):.1f}{unit}の{'増加' if rounded > 0 else '減少'}"


class ReportRAG:
    def __init__(self, client: anthropic.Anthropic, data: pd.DataFrame,
                 templates: List[str]):
        self._validate_data(data)
        RAGSystem.validate_documents(templates)
        with_digits = [t for t in templates if re.search(r"\d", t)]
        if with_digits:
            raise ValueError(f"templates must not contain digits: {with_digits}")
        self.client = client
        self._data = data.copy()
        self._templates = RAGSystem()
        self._templates.build_knowledge_base(templates, f"templates-{uuid.uuid4().hex}")

    @staticmethod
    def _validate_data(data: pd.DataFrame) -> None:
        missing = [c for c in ("month", "region", *COUNT_COLUMNS) if c not in data.columns]
        if missing:
            raise ValueError(f"data: missing columns {missing}")
        counts = data[list(COUNT_COLUMNS)]
        if not all(pd.api.types.is_integer_dtype(dtype) for dtype in counts.dtypes):
            raise ValueError("data: counts must be integers without missing values")
        if (counts < 0).any(axis=None):
            raise ValueError("data: counts must not be negative")
        if data.duplicated(["month", "region"]).any():
            raise ValueError("data: duplicate rows for the same month and region")

    def generate_report(self, request: ReportRequest) -> Report:
        """レポートを作る（APIの呼び出しは1回）

        該当するデータがなければ、APIを呼ぶ前に ValueError にする。
        APIエラーは anthropic.APIError、途中で切れた回答などは
        UnusableResponseError として呼び出し側に伝える。
        """
        facts = self.build_facts(request)
        template = self._templates.search(request.theme, top_k=1)[0]
        text = self._generate(
            f"<facts>\n{facts}\n</facts>\n\n<template>\n{template}\n</template>\n\n"
            f"<theme>\n{request.theme}\n</theme>"
        )
        return Report(text, facts, template, find_unverified_numbers(text, facts))

    def build_facts(self, request: ReportRequest) -> str:
        """依頼の期間と地域で絞り込み、LLMに渡す値をすべて計算する（APIは呼ばない）"""
        if not MONTH_PATTERN.fullmatch(request.month):
            raise ValueError(f"month must be in YYYY-MM format: {request.month!r}")
        current = self._select(request.month, request.region)
        if current.empty:
            raise ValueError(
                f"no data for month={request.month}, region={request.region or 'all'}"
            )
        previous_month = str(pd.Period(request.month, freq="M") - 1)
        previous = self._select(previous_month, request.region)
        # 地域の顔ぶれが違う合計どうしを比べると、増減を誤って伝えてしまう
        comparable = set(current["region"]) == set(previous["region"])
        now = self._summarize(current)
        before = self._summarize(previous) if comparable else {}
        lines = [
            f"対象月: {format_month(request.month)}",
            f"地域: {request.region or '全地域（' + '、'.join(current['region']) + '）'}",
            f"前月: {format_month(previous_month)}" if comparable else "前月との比較: データなし",
        ]
        lines += [self._describe(name, value, before.get(name)) for name, value in now.items()]
        return "\n".join(lines)

    def _select(self, month: str, region: Optional[str]) -> pd.DataFrame:
        rows = self._data[self._data["month"] == month]
        return rows if region is None else rows[rows["region"] == region]

    @staticmethod
    def _summarize(rows: pd.DataFrame) -> Dict[str, float]:
        """件数の合計と、完了件数に対する率（%）"""
        totals = {label: int(rows[column].sum()) for column, label in COUNT_COLUMNS.items()}
        completed = totals["完了件数"]
        if completed == 0:
            return totals
        return {
            **totals,
            "遅延率（遅延件数÷完了件数）": totals["遅延件数"] / completed * 100,
            "取消率（取消件数÷完了件数）": totals["取消件数"] / completed * 100,
        }

    @staticmethod
    def _describe(name: str, value: float, before: Optional[float]) -> str:
        is_count = isinstance(value, int)
        current_text = f"{value:,}件" if is_count else f"{value:.1f}%"
        if before is None or (is_count and before == 0):
            return f"{name}: {current_text}"
        if is_count:
            before_text = f"{before:,}件"
            change = describe_change((value - before) / before * 100, "%")
        else:
            before_text = f"{before:.1f}%"
            # 表示する値どうしの差と合うよう、丸めてから引く
            change = describe_change(round(value, 1) - round(before, 1), "ポイント")
        return f"{name}: {current_text}（前月は{before_text}、前月比は{change}）"

    def _generate(self, prompt: str) -> str:
        message: Any = self.client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=REPORT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}]
        )
        text = "".join(b.text for b in message.content if b.type == "text").strip()
        if not text or message.stop_reason not in COMPLETE_STOP_REASONS:
            raise UnusableResponseError(message.stop_reason, text, message.usage)
        return text


def main() -> None:
    """使用例（APIを1回呼び出す）"""
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    rag = ReportRAG(anthropic.Anthropic(api_key=api_key), DELIVERY_DATA, REPORT_TEMPLATES)
    report = rag.generate_report(
        ReportRequest(theme="配達の遅れは改善しているか", month="2026-11", region="東京")
    )
    print(f"計算済みの値:\n{report.facts}\n")
    print(f"レポート:\n{report.text}\n")
    print(f"確認が必要な数字: {', '.join(report.unverified_numbers) or 'なし'}")


if __name__ == "__main__":
    main()

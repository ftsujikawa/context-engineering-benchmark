# graph_rag.py
"""問い合わせ記録のグラフを使うRAG（code/ch06-rag_block10.py の流れを、動く形にした例）

似た症状の検索 → 関連する問い合わせをグラフでたどる → 順位付け → 回答生成
"""
import os
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import anthropic
import networkx as nx
from dotenv import load_dotenv

from benchmark import COMPLETE_STOP_REASONS, UnusableResponseError
from rag_system import RAGSystem

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4096
SEED_TOP_K = 3  # グラフをたどる起点にする、症状の似た問い合わせの最大数
MAX_HOPS = 2
HOP_DECAY = 0.95  # 1段階離れるごとに関連度へ掛ける値
MAX_TICKETS = 5  # 回答に使う問い合わせの最大数
# 下の架空データで測って決めた値。データを変えたら測り直すこと
MIN_SIMILARITY = 0.81
NO_INFORMATION_MESSAGE = (
    "似た問い合わせが見つかりませんでした。サポート窓口にお問い合わせください。"
)
ANSWER_SYSTEM_PROMPT = (
    "あなたは社内ツールのサポート担当です。<tickets>の問い合わせ記録だけを根拠に、"
    "質問に日本語で簡潔に答えてください。記録は関連度の高い順に並んでいます。"
    "記録が別の問い合わせを参照している場合は、その内容もたどって原因と対処を説明し、"
    "根拠にした問い合わせ番号を書いてください。質問と関係のない記録は使わないでください。"
    "答えが記録の中にない場合は、推測せず、記録にないことを伝え、"
    "「サポート窓口にお問い合わせください」とだけ案内してください。"
)


@dataclass(frozen=True)
class Ticket:
    id: str
    product: str
    symptom: str
    cause: str
    solution: str
    related: Tuple[str, ...] = ()  # 関連する問い合わせの番号


@dataclass(frozen=True)
class GraphAnswer:
    """回答と、回答のために渡した問い合わせ番号（関連度の高い順）"""
    text: str
    ticket_ids: List[str]


# 架空の社内ツールの問い合わせ記録
KEY_ROTATION_STOPPED = "署名鍵の更新が途中で止まっていた"
STORAGE_FULL = "保存領域の使用率が88%を超えた"
TICKETS = [
    Ticket("CS-101", "管理画面", "画面が真っ白のまま、何も表示されない",
           "ログイン情報の取得に失敗していた", "CS-108の対応で解消", ("CS-108",)),
    Ticket("CS-102", "HeatSync", "商品の価格が古いまま更新されない",
           "書き込み先のデータベースが更新を受け付けていなかった",
           "CS-109の対応で解消", ("CS-109",)),
    Ticket("CS-103", "通知サービス", "同じ通知メールが二重に届く",
           "再送の間隔が短すぎた", "再送の間隔を47秒に変更"),
    Ticket("CS-104", "帳票出力", "CSVを開くと日本語が文字化けする",
           "文字コードの指定がなかった", "出力設定で「BOM付き」を選ぶ"),
    Ticket("CS-105", "配送アプリ", "スマートフォンで地図が表示されない",
           "位置情報の許可がなかった", "端末の設定で位置情報を許可する"),
    Ticket("CS-106", "PropelAuth", "パスワード再設定のメールが届かない",
           "送信元が迷惑メールに分類されていた", "送信元のドメインを受信許可に追加する"),
    Ticket("CS-107", "請求システム", "請求書のPDFをダウンロードできない",
           "ブラウザがポップアップを遮断していた", "このサイトのポップアップを許可する"),
    Ticket("CS-108", "PropelAuth", "トークンの発行が遅く、タイムアウトが多発する",
           KEY_ROTATION_STOPPED, "propelctl key resume を実行し、11分待つ"),
    Ticket("CS-109", "StormDB", "夜間の書き込みがすべて拒否される",
           STORAGE_FULL, "stormctl prune を実行し、保持期間を23日に短縮する"),
    Ticket("CS-110", "監視ツール", "グラフの数値が途中から欠けている",
           STORAGE_FULL, "対応中（未解決）"),
    Ticket("CS-111", "社内検索", "検索結果が出るまでに時間がかかる",
           "索引が古くなっていた", "索引を作り直す"),
    Ticket("CS-112", "PropelAuth", "二段階認証のコードが一致しない",
           "端末の時計がずれていた", "端末の時刻を自動設定にする"),
    Ticket("CS-113", "配送アプリ", "起動した直後に強制終了する",
           "管理画面と同じ障害の影響と推定", "CS-101を参照", ("CS-101",)),
    Ticket("CS-114", "勤怠システム", "打刻の取り消しができない",
           "締め処理の後だった", "上長が締めを解除する"),
]


class GraphRAG:
    def __init__(self, client: anthropic.Anthropic, tickets: List[Ticket],
                 min_similarity: float = MIN_SIMILARITY):
        self._validate_tickets(tickets)
        self.client = client
        self.min_similarity = min_similarity
        self._tickets = {ticket.id: ticket for ticket in tickets}
        self._graph = self._build_graph(tickets)
        # 検索結果の文書から問い合わせ番号を引く（同じ症状の記録が複数あってもよい）
        self._ids_by_symptom: Dict[str, List[str]] = defaultdict(list)
        for ticket in tickets:
            self._ids_by_symptom[f"{ticket.product}: {ticket.symptom}"].append(ticket.id)
        self._search = RAGSystem()
        self._search.build_knowledge_base(
            list(self._ids_by_symptom), f"tickets-{uuid.uuid4().hex}"
        )

    @staticmethod
    def _validate_tickets(tickets: List[Ticket]) -> None:
        if not tickets:
            raise ValueError("tickets must not be empty")
        ids = [ticket.id for ticket in tickets]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate ticket ids: {duplicates}")
        for ticket in tickets:
            unknown = sorted(set(ticket.related) - set(ids))
            if unknown:
                raise ValueError(f"{ticket.id}: unknown related tickets {unknown}")

    @staticmethod
    def _build_graph(tickets: List[Ticket]) -> nx.Graph:
        """問い合わせ同士を、関連の記載と共通の原因でつなぐ

        製品ではつながない。製品は多くの問い合わせと結び付くため、
        たどると関係のない記録まで集まってしまう。
        """
        graph = nx.Graph()
        for ticket in tickets:
            # 問い合わせ番号と原因の文章が重なっても混ざらないよう、種類を付ける
            graph.add_edge(("ticket", ticket.id), ("cause", ticket.cause))
            for related_id in ticket.related:
                graph.add_edge(("ticket", ticket.id), ("ticket", related_id))
        return graph

    def retrieve(self, question: str) -> List[Ticket]:
        """質問に関連する問い合わせを、関連度の高い順に返す（APIは呼ばない）"""
        scores: Dict[str, float] = {}
        for document, similarity in self._search.search_with_scores(question, SEED_TOP_K):
            if similarity < self.min_similarity:
                continue
            for seed_id in self._ids_by_symptom[document]:
                distances = nx.single_source_shortest_path_length(
                    self._graph, ("ticket", seed_id), cutoff=MAX_HOPS
                )
                for (kind, name), hops in distances.items():
                    if kind == "ticket":
                        score = similarity * HOP_DECAY ** hops
                        scores[name] = max(score, scores.get(name, score))
        ranked = sorted(scores, key=lambda ticket_id: scores[ticket_id], reverse=True)
        return [self._tickets[ticket_id] for ticket_id in ranked[:MAX_TICKETS]]

    def answer(self, question: str) -> GraphAnswer:
        """質問に答える（APIの呼び出しは最大1回。該当する記録がなければ呼ばない）

        APIエラーは anthropic.APIError、途中で切れた回答などは
        UnusableResponseError として呼び出し側に伝える。
        """
        tickets = self.retrieve(question)
        if not tickets:
            return GraphAnswer(NO_INFORMATION_MESSAGE, [])
        text = self._generate(self._build_prompt(question, tickets))
        return GraphAnswer(text, [ticket.id for ticket in tickets])

    @staticmethod
    def _build_prompt(question: str, tickets: List[Ticket]) -> str:
        records = "\n\n".join(
            f"[{t.id}] 製品: {t.product}\n症状: {t.symptom}\n"
            f"原因: {t.cause}\n対処: {t.solution}"
            for t in tickets
        )
        return f"<tickets>\n{records}\n</tickets>\n\n<question>\n{question}\n</question>"

    def _generate(self, prompt: str) -> str:
        message: Any = self.client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=ANSWER_SYSTEM_PROMPT,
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
    rag = GraphRAG(anthropic.Anthropic(api_key=api_key), TICKETS)
    question = "管理画面を開いても真っ白です。どうすれば直りますか?"
    answer = rag.answer(question)
    print(f"質問: {question}")
    print(f"参照した問い合わせ: {', '.join(answer.ticket_ids) or 'なし'}\n")
    print(f"回答: {answer.text}")


if __name__ == "__main__":
    main()

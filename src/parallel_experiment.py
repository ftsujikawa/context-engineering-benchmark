# parallel_experiment.py
import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, TYPE_CHECKING

from benchmark import ContextEngineeringBenchmark
from custom_config import ExperimentConfig
from test_dataset import knowledge_base, test_cases

if TYPE_CHECKING:
    from monitoring import ExperimentMonitor


class ParallelBenchmark:
    """API呼び出しを並列にして、ベンチマークを短時間で実行する

    使用例:
        runner = ParallelBenchmark(api_key=api_key, max_concurrent=5)
        results = asyncio.run(runner.run_parallel_experiment(
            "claude-haiku-5-5", test_cases, "rag", knowledge_base
        ))
    """

    def __init__(self, api_key: str, max_concurrent: int = 5,
                 monitor: "ExperimentMonitor | None" = None):
        if type(max_concurrent) is not int or max_concurrent < 1:
            raise ValueError("max_concurrent must be an integer of 1 or more")
        self.max_concurrent = max_concurrent
        # 完了した結果は benchmark.results にも、終わった順に1件ずつ残る
        self.benchmark = ContextEngineeringBenchmark(api_key=api_key, monitor=monitor)

    async def run_parallel_experiment(
        self, model: str, test_cases: list[dict], strategy: str = "zero",
        knowledge_base: list[str] | None = None, top_k: int = 3
    ) -> list[dict]:
        """1つのモデルと条件（zero / rag）を測定し、質問と同じ順で全件を返す

        APIエラーになった質問も除かず、score が None の結果として返す。
        """
        jobs = self._prepare_jobs(model, test_cases, strategy, knowledge_base, top_k)
        loop = asyncio.get_running_loop()
        # 同時実行数はスレッド数で制限する。レート制限（429）はSDKが自動で再試行する
        executor = ThreadPoolExecutor(max_workers=self.max_concurrent)
        try:
            return list(await asyncio.gather(
                *(loop.run_in_executor(executor, job) for job in jobs)
            ))
        finally:
            # 想定外の例外で中断したときは、未開始の呼び出しを取り消す（料金の発生を防ぐ）
            executor.shutdown(wait=True, cancel_futures=True)

    def _prepare_jobs(
        self, model: str, test_cases: list[dict], strategy: str,
        knowledge_base: list[str] | None, top_k: int
    ) -> list[Callable[[], dict[str, Any]]]:
        """入力の検証と文書の検索を先に済ませ、API呼び出しだけを並列実行用に残す"""
        cases = self.benchmark._validate_test_cases(test_cases)
        if strategy == "zero":
            return [partial(self.benchmark._run_zero_case, model, case) for case in cases]
        if strategy == "rag":
            if knowledge_base is None:
                raise ValueError("knowledge_base is required for the rag strategy")
            retrieved = self.benchmark._retrieve_documents(cases, knowledge_base, top_k)
            return [
                partial(self.benchmark._run_rag_case, model, case, scored_docs)
                for case, scored_docs in zip(cases, retrieved)
            ]
        raise ValueError(f"unsupported context strategy {strategy!r}")


def summarize(results: list[dict]) -> str:
    """件数・エラー数・平均スコア（採点できた分だけ）を1行にまとめる"""
    scores = [r["score"] for r in results if r["score"] is not None]
    errors = sum(1 for r in results if r.get("error"))
    mean = f"{sum(scores) / len(scores):.3f}" if scores else "n/a"
    return f"{len(results)}件, エラー{errors}件, 平均スコア {mean}"


async def run_all(runner: ParallelBenchmark, config: ExperimentConfig) -> list[dict]:
    """設定のモデル×戦略を順に測定する（各条件の中の質問を並列に送る）"""
    all_results = []
    for model in config.get_models():
        for strategy in config.get_context_strategies():
            kb = knowledge_base if strategy == "rag" else None
            started = time.perf_counter()
            results = await runner.run_parallel_experiment(
                model, test_cases, strategy, kb, config.get_top_k()
            )
            elapsed = time.perf_counter() - started
            print(f"{model} / {strategy}: {summarize(results)}, {elapsed:.1f}秒")
            all_results.extend(results)
    return all_results


if __name__ == "__main__":
    import argparse
    import os

    from dotenv import load_dotenv

    from main_experiment import check_packages

    parser = argparse.ArgumentParser(
        description="API呼び出しを並列にして実験する（結果はCSVに保存せず、要約だけを表示する）"
    )
    parser.add_argument("--config", help="設定ファイル（JSON）。省略時は既定の設定")
    parser.add_argument("--max-concurrent", type=int, default=5,
                        help="同時に送るAPI呼び出しの数（既定: 5）")
    args = parser.parse_args()
    experiment_config = ExperimentConfig(args.config)
    check_packages(experiment_config.get_context_strategies())
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is not set")
    parallel_runner = ParallelBenchmark(api_key, max_concurrent=args.max_concurrent)
    finished = asyncio.run(run_all(parallel_runner, experiment_config))
    print(f"完了（{len(finished)}件）")

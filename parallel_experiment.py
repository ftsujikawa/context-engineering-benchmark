# parallel_experiment.py
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

from benchmark import ContextEngineeringBenchmark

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
                 monitor: Optional["ExperimentMonitor"] = None):
        if type(max_concurrent) is not int or max_concurrent < 1:
            raise ValueError("max_concurrent must be an integer of 1 or more")
        self.max_concurrent = max_concurrent
        # 完了した結果は benchmark.results にも、終わった順に1件ずつ残る
        self.benchmark = ContextEngineeringBenchmark(api_key=api_key, monitor=monitor)

    async def run_parallel_experiment(
        self, model: str, test_cases: List[Dict], strategy: str = "zero",
        knowledge_base: Optional[List[str]] = None, top_k: int = 3
    ) -> List[Dict]:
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
        self, model: str, test_cases: List[Dict], strategy: str,
        knowledge_base: Optional[List[str]], top_k: int
    ) -> List[Callable[[], Dict[str, Any]]]:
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

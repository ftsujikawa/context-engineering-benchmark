# main_experiment.py
import argparse
import importlib.util
import os
import sys
from typing import Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

from benchmark import ContextEngineeringBenchmark
from custom_config import ExperimentConfig
from monitoring import ExperimentMonitor
from test_dataset import knowledge_base, test_cases

LOG_FILE = "experiment.log"
# RAG測定で初めて読み込まれるパッケージ（import名: pipでの名前）
RAG_PACKAGES = {
    "chromadb": "chromadb",
    "sentence_transformers": "sentence-transformers",
}


def check_packages(strategies: List[str]) -> None:
    """測定の途中で止まって料金が無駄にならないよう、不足を先に検出する"""
    if "rag" not in strategies:
        return
    missing = [
        pip_name for module, pip_name in RAG_PACKAGES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise RuntimeError(
            f"RAG測定に必要なパッケージがありません: {', '.join(missing)}\n"
            f"インストール: {sys.executable} -m pip install {' '.join(missing)}"
        )


def run_strategy(benchmark: ContextEngineeringBenchmark, strategy: str,
                 model: str, top_k: int) -> List[Dict]:
    if strategy == "zero":
        return benchmark.run_zero_context_test(model, test_cases)
    if strategy == "rag":
        return benchmark.run_rag_test(model, test_cases, knowledge_base, top_k=top_k)
    raise ValueError(f"unsupported context strategy {strategy!r}")


def run_full_experiment(config: Optional[ExperimentConfig] = None) -> List[Dict]:
    config = config or ExperimentConfig()
    config.validate()
    check_packages(config.get_context_strategies())
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    monitor = ExperimentMonitor(LOG_FILE)
    monitor.start_experiment(
        f"models={config.get_models()}, strategies={config.get_context_strategies()}, "
        f"top_k={config.get_top_k()}"
    )
    try:
        results = run_models(ContextEngineeringBenchmark(api_key, monitor), config)
    except BaseException as e:  # Ctrl+Cによる中断も、完了と区別できるように記録する
        monitor.logger.error(f"Experiment aborted: {type(e).__name__}")
        raise
    monitor.finish_experiment()
    return results


def run_models(benchmark: ContextEngineeringBenchmark,
               config: ExperimentConfig) -> List[Dict]:
    all_results = []
    for model in config.get_models():
        print(f"Testing {model}...")
        model_results = [
            result
            for strategy in config.get_context_strategies()
            for result in run_strategy(benchmark, strategy, model, config.get_top_k())
        ]
        # 結果の保存（後のモデルで失敗しても残るよう、モデルごとに書き出す）
        output_path = f"results_{model.replace('-', '_')}.csv"
        pd.DataFrame(model_results).to_csv(output_path, index=False)
        all_results.extend(model_results)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ゼロコンテキストとRAGの比較実験")
    parser.add_argument("--config", help="設定ファイル（JSON）。省略時は既定の設定")
    results = run_full_experiment(ExperimentConfig(parser.parse_args().config))
    print(f"実験完了！（{len(results)}件、ログ: {LOG_FILE}）")

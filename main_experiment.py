# main_experiment.py
import argparse
import os
from typing import Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

from benchmark import ContextEngineeringBenchmark
from custom_config import ExperimentConfig
from test_dataset import knowledge_base, test_cases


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
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    benchmark = ContextEngineeringBenchmark(api_key=api_key)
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
    print(f"実験完了！（{len(results)}件）")

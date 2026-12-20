# main_experiment.py
import os
from typing import Dict, List

import pandas as pd
from dotenv import load_dotenv

from benchmark import ContextEngineeringBenchmark
from test_dataset import knowledge_base, test_cases

MODELS = [
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
]


def run_full_experiment() -> List[Dict]:
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    benchmark = ContextEngineeringBenchmark(api_key=api_key)
    all_results = []
    for model in MODELS:
        print(f"Testing {model}...")
        # ゼロコンテキストテスト
        zero_results = benchmark.run_zero_context_test(model, test_cases)
        # RAGテスト
        rag_results = benchmark.run_rag_test(model, test_cases, knowledge_base)
        model_results = zero_results + rag_results
        # 結果の保存（後のモデルで失敗しても残るよう、モデルごとに書き出す）
        output_path = f"results_{model.replace('-', '_')}.csv"
        pd.DataFrame(model_results).to_csv(output_path, index=False)
        all_results.extend(model_results)
    return all_results


if __name__ == "__main__":
    results = run_full_experiment()
    print(f"実験完了！（{len(results)}件）")

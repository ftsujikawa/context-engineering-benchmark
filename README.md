<p align="center">
  <img src="cover.png" alt="Context Engineering実践入門" width="300" />
</p>

# Context Engineering Benchmark

LLMの回答品質がコンテキストの与え方によってどう変わるかを定量検証したベンチマーク実験のコードと結果です。

## 概要

架空の社内ツール3つ(PropelAuth, StormDB, HeatSync)を使い、5段階のコンテキスト戦略でLLMの回答品質を測定しました。

### 5段階のコンテキスト戦略

| # | 戦略 | 説明 |
|---|------|------|
| 1 | Zero Context | コンテキストなし(ベースライン) |
| 2 | System Prompt | システム指示のみ |
| 3 | Few-shot | お手本付き |
| 4 | RAG | 外部知識注入 |
| 5 | Full CE | 全要素統合 |

### 主要な発見

- コンテキスト設計により回答品質が **最大4.6倍** 向上
- **RAGが効果の8割** を占める(最大のブレイクスルーポイント)
- 小型モデル + RAG > 大型モデル単体(Haiku+RAG 11.8 vs Sonnet単体 5.3)
- 大規模モデルほど「もっともらしい嘘」をつく

### 評価軸(各5点満点)

- **Factual Accuracy**: 事実正確性
- **Hallucination**: ハルシネーション(低いほど良い)
- **Specificity**: 具体性
- **Honesty**: 誠実性

## セットアップ

```bash
pip install anthropic numpy
```

`benchmark.py` でRAG測定を行う場合は、以下も必要です(Python 3.10以降)。

```bash
pip install sentence-transformers chromadb
```

RAG測定の初回実行時に、埋め込みモデル `intfloat/multilingual-e5-small`(約470MB)が自動でダウンロードされます。

## 使い方

```bash
# APIキーを設定
export ANTHROPIC_API_KEY=your_key_here

# 実験を実行
python code/run_experiment.py
```

### ゼロコンテキストとRAGの比較(benchmark.py)

リポジトリのルートで実行します。質問1件につき、測定ごとにAPIを1回呼び出します。

```python
import os

from benchmark import ContextEngineeringBenchmark

knowledge_base = [
    "StormDBは社内向けの時系列データベースです。既定のポートは7419です。",
    "HeatSyncはキャッシュ同期ツールです。同期間隔は既定で17秒です。",
]
test_cases = [
    {
        "id": "q01",
        "prompt": "StormDBの既定のポート番号を教えてください。",
        "expected": {"keywords": ["7419"]},
    },
]

benchmark = ContextEngineeringBenchmark(os.environ["ANTHROPIC_API_KEY"])
model = "claude-haiku-5-5"
zero = benchmark.run_zero_context_test(model, test_cases)
rag = benchmark.run_rag_test(model, test_cases, knowledge_base)

for result in zero + rag:
    print(result["context_type"], result["prompt_id"], result["score"], result["error"])
```

`score` は、回答に含まれるキーワードの割合(0〜1)です。APIエラーや途中で切れた回答は `None` になり、理由が `error` に入ります。上の5段階の実験で使った評価軸とは別の、簡易的な採点です。

RAG測定では、次の点に注意してください。

- **文書の長さ**: `knowledge_base` の文書は、1件あたり512トークンまでです。超える文書があると、APIを呼び出す前に `ValueError` で停止し、該当する文書の番号(0始まり)とトークン数を表示します。長い文書は分割して渡してください。
- **検索の確認**: RAGの結果には、質問と最も近い文書との類似度が `top_similarity` として入ります。無関係な質問にも必ず文書が返るため、値が低い結果は、検索に失敗していないか確認してください。架空の文書10件での試行では、正しい文書が見つかった質問で0.84〜0.96、無関係な質問で0.79以下でした。差が小さいため、基準値は実際の文書で決めてください。

## ディレクトリ構成

```
├── code/          # 本書の全コードブロック(96ファイル)
├── results/       # 実験結果データ
├── benchmark.py   # ゼロコンテキストとRAGの比較
├── rag_system.py  # benchmark.pyが使う文書検索
├── LICENSE        # MIT License
└── README.md
```

:::note
`requirements.txt` やテストコードは意図的に含めていません。本リポジトリは書籍のコードブロックを章単位で参照するためのリファレンスです。環境構築の手順は書籍の付録Bを参照してください。
:::

## 書籍

本リポジトリは以下の書籍の実験データです：

- **「LLMを『嘘つき』から『専門家』に変える技術 — Context Engineering実践入門」** (ken imoto著)
  - Zenn: https://zenn.dev/kenimo49/books/context-engineering
  - Amazon Kindle: (準備中)

## ライセンス

MIT License

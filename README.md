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

実験の一括実行(`main_experiment.py`)と分析(`analysis.py`)には、さらに以下が必要です。

```bash
pip install pandas python-dotenv matplotlib seaborn psutil
```

### APIキーの設定と接続確認(access_test.py)

APIキーを環境変数 `ANTHROPIC_API_KEY` に設定するか、リポジトリのルートに `.env` ファイルを作って次のように書きます。両方ある場合は、環境変数が優先されます。

```
ANTHROPIC_API_KEY=your_key_here
```

`.env` は、自分だけが読めるように `chmod 600 .env` で権限を制限し、Gitにはコミットしないでください。

設定したら、接続を確認します(`anthropic` と `python-dotenv` が必要です)。

```bash
# APIを1回呼び出します
python src/access_test.py
```

「接続成功」と表示されれば準備完了です。「接続失敗」の場合は、続けて表示される原因を確認してください。

| 表示 | 主な原因 |
|------|----------|
| `ANTHROPIC_API_KEY が設定されていません` | 環境変数も `.env` も設定されていない |
| `AuthenticationError` | APIキーが間違っている、または無効になっている |
| `APIConnectionError` | ネットワークに接続できない |

`.env` を読み込むのは、`src/` のスクリプトをコマンドとして実行した場合です(`access_test.py`、`main_experiment.py`、`parallel_experiment.py`、`support_rag.py`、`graph_rag.py`、`report_rag.py`)。ほかのコード例では、環境変数を設定するか、下の `parallel_experiment.py` のコード例のように `load_dotenv()` を呼び出してください。`load_dotenv()` は、実行したスクリプトのフォルダから上のフォルダへ順に `.env` を探します(対話モードやJupyter Notebookでは、今いるフォルダから探します)。標準入力からコードを渡して実行する場合(`python - < script.py` など)は探せずにエラーになるため、`load_dotenv(".env")` のようにパスを指定してください。

## 使い方

コードは `src/` にあります。コマンドは、リポジトリのルートで `python src/main_experiment.py` のように実行します。結果のファイル(`results_*.csv`、`experiment_results.png`、`experiment.log`)は、実行したフォルダ(ルート)に保存されます。

以下のPythonのコード例は、`src/` のモジュールをimportします。`src/` をimportのパスに加えて実行してください(例: `PYTHONPATH=src python my_script.py`)。

```bash
# APIキーを設定
export ANTHROPIC_API_KEY=your_key_here

# 実験を実行(APIを40回呼び出します)
python src/main_experiment.py

# 結果を集計し、グラフを作成
python src/analysis.py
```

### ゼロコンテキストとRAGの比較(benchmark.py)

リポジトリのルートで、`src/` をimportのパスに加えて実行します。質問1件につき、測定ごとにAPIを1回呼び出します。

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

### 実験の一括実行と分析(main_experiment.py, analysis.py)

`test_dataset.py` の架空の10文書・10問を使い、2つのモデルでゼロコンテキストとRAGを比較します。APIキーは環境変数のほか、リポジトリのルートに置いた `.env` ファイルの `ANTHROPIC_API_KEY=...` からも読み込みます。

```bash
# 実験を実行(既定の設定ではAPIを40回呼び出します)
python src/main_experiment.py

# 点数とコストを集計し、グラフを保存
python src/analysis.py
```

結果はモデルごとに `results_<モデル名>.csv`、グラフは `experiment_results.png` に保存されます。**再実行すると上書きされる**ため、残したい結果は別名で保存してください。`analysis.py` は `results_*.csv` をすべて読み込むので、別名は `results_` 以外で始めるか、別のフォルダに移してください。

条件を変えるには、変えたい項目だけを書いたJSONファイルを作り、`--config` で指定します。

```json
{
  "models": ["claude-haiku-5-5"],
  "context_strategies": ["zero", "rag"],
  "top_k": 1
}
```

```bash
python src/main_experiment.py --config my_experiment_config.json
```

| 項目 | 内容 | 既定値 |
|------|------|--------|
| `models` | 測定するモデル | `claude-haiku-5-5`, `claude-sonnet-5-5` |
| `context_strategies` | `zero`(コンテキストなし)と `rag` | 両方 |
| `top_k` | RAGで1問あたりに渡す文書の最大数 | 3 |

ほかのモデルのコストを計算するには、`analysis.py` の `PRICING` に料金を追加してください。

#### 実行結果の例(2026年12月21日、各問1回)

| モデル | 条件 | 平均スコア | 10問の料金(米ドル) |
|--------|------|-----------|--------------------|
| Haiku 5.5 | ゼロコンテキスト | 0.00 | 0.0048 |
| Haiku 5.5 | RAG | 1.00 | 0.0009 |
| Sonnet 5.5 | ゼロコンテキスト | 0.05 | 0.0884 |
| Sonnet 5.5 | RAG | 1.00 | 0.0182 |

この結果は、次の点に注意して読んでください。

- 文書を読まないと答えられない質問なので、点数の差は当然の結果です。実際の業務での効果を示すものではありません。
- RAGは両モデルとも満点のため、このデータではモデルの優劣を判断できません。
- RAGの料金が低いのは、文書がない場合より回答が短くなり、出力トークンが減ったためです。長い文書を渡すと、料金は増えます。

### API呼び出しの並列実行(parallel_experiment.py)

`ParallelBenchmark` を使うと、複数の質問を同時にAPIへ送り、測定時間を短縮できます。料金の計算方法は変わりません。

コマンドとして実行すると、設定のモデルと条件(zero / rag)を順に測定し、条件ごとに件数・エラー数・平均スコア・所要時間を表示します。

```bash
python src/parallel_experiment.py
python src/parallel_experiment.py --config my_experiment_config.json --max-concurrent 3
```

- `--config` は `main_experiment.py` と同じ設定ファイルです。既定の設定では、APIを40回呼び出します。
- `--max-concurrent` は同時に送るリクエスト数です(既定値は5)。
- 結果はCSVにもログにも保存しません。`main_experiment.py` の結果ファイルは上書きされません。結果を保存・分析したい場合は、`main_experiment.py` を使ってください。

Pythonのコードから使う場合は、次のように書きます。

```python
import asyncio
import os

from dotenv import load_dotenv

from parallel_experiment import ParallelBenchmark
from test_dataset import knowledge_base, test_cases

load_dotenv()
runner = ParallelBenchmark(api_key=os.environ["ANTHROPIC_API_KEY"], max_concurrent=5)

# ゼロコンテキスト(APIを10回呼び出します)
zero_results = asyncio.run(
    runner.run_parallel_experiment("claude-haiku-5-5", test_cases, "zero")
)

# RAG(APIを10回呼び出します)
rag_results = asyncio.run(
    runner.run_parallel_experiment("claude-haiku-5-5", test_cases, "rag", knowledge_base, top_k=3)
)
```

- 結果は質問と同じ順で返り、形式は `benchmark.py` と同じです。CSVには保存されません。
- APIエラーなどで採点できなかった質問も除かれず、`score` が `None`、`error` に理由が入ります。平均点を計算するときは除いてください。
- Jupyter Notebookでは、`asyncio.run(...)` の代わりに `await runner.run_parallel_experiment(...)` と書きます。

`max_concurrent` は同時に送るリクエスト数の上限です(1以上の整数、既定値は5)。大きくすると速くなりますが、APIのレート制限(429エラー)にかかりやすくなります。429エラーはSDKが自動で2回まで再試行します。それでも `error` に429が残る場合は、値を下げてください。

### 実験のログ(monitoring.py)

`main_experiment.py` を実行すると、API呼び出しの記録が `experiment.log` に残ります。実行するたびに追記されるので、不要になったら削除してください。

```
2026-12-21 10:00:00,000 - INFO - Starting experiment: models=['claude-haiku-5-5'], strategies=['zero', 'rag'], top_k=3
2026-12-21 10:00:00,001 - INFO - System info - CPU: 6, Memory: 66.2GB
2026-12-21 10:00:05,000 - INFO - API call - Model: claude-haiku-5-5, Success: True, Time: 4.99s
2026-12-21 10:00:06,000 - WARNING - API call - Model: claude-haiku-5-5, Success: False, Time: 1.00s, Error: prompt_id=q02: Connection error.
...
2026-12-21 10:01:00,000 - INFO - Experiment completed in 60.0s
2026-12-21 10:01:00,000 - INFO - Total API calls: 20, Errors: 1
```

(値は説明用の例です)

- **`Success: False`**: APIエラーのほか、回答が途中で切れた場合や拒否された場合も含みます。結果の `score` が空になる質問と同じです。
- **`Time`**: 1問にかかった時間です。SDKの自動再試行の時間も含みます。
- **`Progress`**: 呼び出し100回ごとに、経過時間とエラー率を記録します。
- **`Experiment aborted`**: エラーやCtrl+Cで中断したことを示します。

失敗だけを見るには、次のように絞り込みます。

```bash
grep -E "WARNING|ERROR" experiment.log
```

`benchmark.py` や `parallel_experiment.py` を直接使う場合は、`monitor` を渡したときだけ記録します。開始と終了は自分で呼び出してください。

```python
import os

from benchmark import ContextEngineeringBenchmark
from monitoring import ExperimentMonitor
from test_dataset import test_cases

monitor = ExperimentMonitor("my_experiment.log")
benchmark = ContextEngineeringBenchmark(os.environ["ANTHROPIC_API_KEY"], monitor=monitor)

# APIを10回呼び出します
monitor.start_experiment("ゼロコンテキストの測定")
results = benchmark.run_zero_context_test("claude-haiku-5-5", test_cases)
monitor.finish_experiment()
```

並列実行では、`ParallelBenchmark(api_key=..., monitor=monitor)` のように渡します。

### 会話の流れを踏まえて答えるサポートRAG(support_rag.py)

書籍の第6章にあるDoorDashの例(`code/ch06-rag_block9.py`)の流れを、動く形にしたサンプルです。書籍のコードは説明用で、単体では動きません。`anthropic`、`sentence-transformers`、`chromadb`、`python-dotenv` が必要です。

```bash
# 付属の使用例を実行(APIを2回呼び出します)
python src/support_rag.py
```

次の順に処理します。

1. それまでの会話を要約する(会話がなければ省略)
2. 質問と要約を使って、サポート記事と過去の解決事例を別々に検索する
3. 類似度が下限より低い文書を除く。1件も残らなければ、回答用のAPIは呼ばず、窓口への問い合わせを案内する
4. 残った文書と要約をもとに回答する

要約を使うので、「それはどうすればいいですか?」のような、前の会話を指す質問にも答えられます。付属の記事と事例は、架空の配達サービスのものです。自分の文書を使う場合は、次のように渡します。

```python
import os

import anthropic

from support_rag import SupportRAG

articles = [
    "返品の受付: 商品の到着から13日以内に、マイページの「返品」から申請します。",
    "送料: 全国一律460円です。6800円以上の注文は無料です。",
]
cases = ["事例: 返品ボタンが表示されなかった。注文した時のアカウントでログインし直すと表示された。"]

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
rag = SupportRAG(client, articles, cases, min_similarity=0.81)

history = [
    {"role": "user", "content": "買った服のサイズが合いませんでした。"},
    {"role": "assistant", "content": "返品をご希望ですか?"},
]
answer = rag.answer(history, "はい。いつまでにすればいいですか?")
print(answer.text)      # 回答
print(answer.articles)  # 根拠にした記事
print(answer.cases)     # 根拠にした事例
```

- **類似度の下限**: 既定値の0.81は、付属のデータに合わせた値です。文書を変えたら、関連する質問と無関係な質問の類似度を調べて決め直してください。下限だけでは無関係な文書を除ききれないため、回答時にも「情報になければ分からないと伝える」よう指示しています。
- **回答の確認**: 指示していても、記事にない連絡先や窓口が回答に加わることがあります。実際の業務で使う前に、回答の内容を確認してください。

### 問い合わせ記録のグラフをたどるRAG(graph_rag.py)

書籍の第6章にあるLinkedInの例(`code/ch06-rag_block10.py`)の流れを、動く形にしたサンプルです。書籍のコードは説明用で、単体では動きません。`anthropic`、`sentence-transformers`、`chromadb`、`python-dotenv` のほか、`networkx` が必要です。

```bash
pip install networkx

# 付属の使用例を実行(APIを1回呼び出します)
python src/graph_rag.py
```

次の順に処理します。

1. 症状の似た問い合わせを、類似度検索で最大3件探す。見つからなければ、APIは呼ばず、窓口への問い合わせを案内する
2. 見つかった記録から、「関連する問い合わせ」と「共通の原因」のつながりを2段階までたどる
3. 関連度の高い順に、最大5件に絞る
4. 絞った記録をもとに回答する

「CS-108の対応で解消」のように、対処法が別の記録に書かれている場合でも、つながりをたどって答えられます。付属の記録は架空のものです。自分の記録を使う場合は、次のように渡します。

```python
import os

import anthropic

from graph_rag import GraphRAG, Ticket

tickets = [
    # Ticket(番号, 製品, 症状, 原因, 対処, 関連する問い合わせの番号)
    Ticket("T-1", "予約サイト", "予約ボタンを押しても反応しない",
           "在庫システムの停止", "T-2の対応で解消", ("T-2",)),
    Ticket("T-2", "在庫システム", "夜間の集計が終わらない",
           "一時ファイルがたまっていた", "stockctl clean を実行する"),
    Ticket("T-3", "会員証アプリ", "バーコードが表示されない",
           "画面の明るさが低すぎた", "明るさを上げて開き直す"),
]

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
rag = GraphRAG(client, tickets, min_similarity=0.81)

answer = rag.answer("予約のボタンが押せません。どうすれば直りますか?")
print(answer.text)        # 回答
print(answer.ticket_ids)  # 回答のために渡した記録の番号(関連度の高い順)
```

- **つながりの作り方**: 共通の原因は、`cause` の文章が完全に同じ記録どうしをつなぎます。同じ原因は同じ書き方にそろえてください。
- **類似度の下限**: 既定値の0.81は、付属の記録に合わせた値です。記録を変えたら、関連する質問と無関係な質問の類似度を調べて決め直してください。
- **渡す記録**: `ticket_ids` には、質問と関係の薄い記録が混ざることがあります。実際に根拠にした番号は、回答の文中に書くよう指示しています。
- **回答の確認**: 記録にない手順が回答に加わることがあります。実際の業務で使う前に、回答の内容を確認してください。

### データからレポートを作るRAG(report_rag.py)

書籍の第6章にあるGrabの例(`code/ch06-rag_block11.py`)の流れを、動く形にしたサンプルです。書籍のコードは説明用で、単体では動きません。`anthropic`、`sentence-transformers`、`chromadb`、`python-dotenv`、`pandas` が必要です。

```bash
# 付属の使用例を実行(APIを1回呼び出します)
python src/report_rag.py
```

次の順に処理します。

1. 依頼の月と地域でデータを絞り込む。該当するデータがなければ、APIを呼ぶ前に `ValueError` で停止する
2. 件数、遅延率、取消率、前月からの変化を計算する
3. 依頼の内容に合うレポートのひな形を1つ検索する
4. 計算済みの値だけを渡して、文章にする
5. レポート内の数字を計算済みの値と照合し、一致しないものを `unverified_numbers` に入れる

付属のデータは、架空の配達実績です。自分のデータを使う場合は、次のように渡します。

```python
import os

import anthropic
import pandas as pd

from report_rag import ReportRAG, ReportRequest

data = pd.DataFrame(
    [
        ("2026-10", "名古屋", 5210, 168, 94),
        ("2026-11", "名古屋", 5480, 197, 88),
    ],
    # 月, 地域, 完了件数, 遅延件数, 取消件数
    columns=["month", "region", "completed", "late", "cancelled"],
)
templates = [
    "遅延の状況報告: 配達の遅れを確認する。構成は、結論、遅延率と前月からの変化。",
    "月次の実績報告: 全体の件数をまとめる。構成は、概要、件数の推移。",
]

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
rag = ReportRAG(client, data, templates)

report = rag.generate_report(
    ReportRequest(theme="配達の遅れは増えているか", month="2026-11", region="名古屋")
)
print(report.text)                # レポート
print(report.facts)               # 計算済みの値
print(report.unverified_numbers)  # 確認が必要な数字(空なら、すべて一致)
```

- **地域の指定**: `region` を省略すると、全地域の合計になります。前月と地域の顔ぶれが違う場合は、誤解を招くため比較しません。
- **数字の検証の限界**: 照合するのは数値と単位の組み合わせだけです。「増加」と「減少」の取り違え、別の項目の値を書いた誤り、漢数字は検出できません。`unverified_numbers` が空でも、公開する前に内容を確認してください。
- **ひな形**: 過去の値が今回のレポートに混ざらないよう、数字を含むひな形は登録できません。

### RAGの例で使うモデルの変更(llm_client.py)

`support_rag.py`、`graph_rag.py`、`report_rag.py` は、`llm_client.py` の `generate_text` でモデルを呼び出します。3つの例で使うモデルは、このファイルの `MODEL` でまとめて変えられます(既定値は `claude-haiku-5-5`)。モデルによって料金が変わります。`benchmark.py` と `main_experiment.py` には影響しません。

エラーの種類も3つの例で共通です。APIエラーは `anthropic.APIError`、空の回答や途中で切れた回答は `benchmark.UnusableResponseError` として発生します。

## ディレクトリ構成

```
├── code/          # 本書の全コードブロック(96ファイル)
├── results/       # 実験結果データ
├── src/           # 実験と例のコード
│   ├── access_test.py         # APIキーと接続の確認
│   ├── benchmark.py           # ゼロコンテキストとRAGの比較
│   ├── rag_system.py          # benchmark.pyが使う文書検索
│   ├── main_experiment.py     # 実験の一括実行
│   ├── parallel_experiment.py # API呼び出しの並列実行
│   ├── support_rag.py         # 会話の流れを踏まえて答えるRAGの例
│   ├── graph_rag.py           # 問い合わせ記録のグラフをたどるRAGの例
│   ├── report_rag.py          # データからレポートを作るRAGの例
│   ├── llm_client.py          # 上の3つの例に共通のモデル呼び出し
│   ├── monitoring.py          # 実験のログの記録
│   ├── custom_config.py       # 実験の設定
│   ├── test_dataset.py        # 実験に使う質問と文書(架空)
│   ├── analysis.py            # 点数とコストの集計、グラフ
│   ├── rag_impl.py            # 評価関数(事実精度、回答完全性、類似度)
│   ├── domain_evaluator.py    # 分野別の簡易評価(一般、法務、技術)
│   └── data_preprocessor.py   # 手持ちの文書やQ&Aの読み込み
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

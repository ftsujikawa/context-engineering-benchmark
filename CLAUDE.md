# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## このリポジトリについて

書籍「LLMを『嘘つき』から『専門家』に変える技術 — Context Engineering実践入門」のコードです。互いに独立した2つの部分からなります。

- `code/`: 書籍のコードブロックを、1ブロック1ファイルで置いたもの（`ch06-rag_block9.py` など）。説明用で、ほとんどは単体では動きません。動く形にしたものは `src/` にあり、どのブロックをもとにしたかをモジュールのdocstringに書いています。
- `src/`: 動く実験コード。ゼロコンテキストとRAGを比べるベンチマークと、RAGの例3つ（サポート、グラフ、レポート）があります。

README の「5段階のコンテキスト戦略」とその結果は、書籍の実験についての説明です。`src/` が実装している戦略は `zero` と `rag` の2つだけです（`custom_config.SUPPORTED_STRATEGIES`）。`results/*.md` も書籍の実験のレポートで、`src/` の出力ではありません。

README のクイックスタートにある `python code/run_experiment.py` は、存在しないファイルを指しています。

## 環境とコマンド

`.venv/bin/python`（Python 3.14）を使います。リポジトリのルート自体もvenvになっていて（`bin/`、`lib/`、`pyvenv.cfg`）、`.gitignore` が `*` です。下の「Gitの運用」を参照してください。

APIキーは、環境変数 `ANTHROPIC_API_KEY` か、リポジトリのルートの `.env` から読み込みます。コマンドはすべてリポジトリのルートで実行します。モジュールどうしは `from benchmark import ...` のように名前でimportしており、`python src/x.py` で実行すると `src/` が `sys.path` に入るため動きます。出力ファイルは、実行したフォルダに保存されます。

```bash
.venv/bin/python src/access_test.py              # APIキーと接続の確認（APIを1回呼び出す）
.venv/bin/python src/main_experiment.py          # 2モデル × zero/rag × 10問 = APIを40回呼び出す
.venv/bin/python src/main_experiment.py --config my.json   # 変えたい項目だけを書く: models, context_strategies, top_k
.venv/bin/python src/analysis.py                 # API呼び出しなし: 集計、コスト、experiment_results.png
.venv/bin/python src/parallel_experiment.py [--config my.json] [--max-concurrent N]   # 要約を表示するだけで、何も保存しない
.venv/bin/python src/support_rag.py              # APIを2回呼び出す。graph_rag.py と report_rag.py は1回ずつ
PYTHONPATH=src .venv/bin/python my_script.py     # src/ をimportするコードを実行する
```

`main_experiment.py` は `results_<モデル名>.csv` を**上書き**し、`experiment.log` に追記します。`analysis.py` は `experiment_results.png` を上書きします。どれもgitで管理していないため、残したい場合は再実行の前に別の場所へコピーしてください。

テストと `requirements.txt` は、意図的に置いていません（README の注記を参照）。Ruffはエディタでだけ動き、コマンドラインにはインストールされていません。ほとんどのモジュールには `__main__` ブロックがないので、動作を確かめるときはimportして呼び出します。

標準入力から渡したコード（`python - <<EOF`）で `load_dotenv()` を呼ぶと、`AssertionError` になります。その場合は `load_dotenv(".env")` を使ってください。

## アーキテクチャ

**ベンチマークの流れ。** `main_experiment.py` は `ExperimentConfig`（`custom_config.py`。未知の項目や不正な値はエラーになる）を読み込みます。そして `test_dataset.py`（架空の10文書と10問）を対象に、モデルと戦略ごとに `ContextEngineeringBenchmark`（`benchmark.py`）を実行します。モデルは1つずつ順に測定します。`parallel_experiment.ParallelBenchmark` も同じベンチマークのオブジェクトを使います。入力の検証と文書の検索を先に済ませ、API呼び出しだけをスレッドプールで並列に送ります。結果は質問と同じ順で返ります。

**採点。** スコアは、`expected['keywords']` のうち回答に含まれるものの割合です。含まれるかどうかは `benchmark.contains_term` で調べます。この関数はNFKC正規化、小文字化、桁区切りの除去を行い、数字の部分一致は認めません（`137日` の中の `37日` は一致しない）。`rag_impl.EvaluationMetrics` と `domain_evaluator.py` も、この関数を使っています。
- 採点するのは、`stop_reason` が `COMPLETE_STOP_REASONS` に含まれる回答だけです。それ以外は `UnusableResponseError` になり、その行は `score=None` と `error` を持ったまま残ります。
- 平均を計算するときは、`None` のスコアを除いてください。`analysis.py` は、これを `unscored` として数えます。
- キーワードの一致で採点するため、キーワードがよく使われる語の場合、ゼロコンテキストの回答でも偶然点数が付くことがあります（例: q07の `火曜` / `木曜`）。

**検索。** `rag_system.RAGSystem` は、`EMBEDDING_REVISION` で版を固定した `intfloat/multilingual-e5-small` と、メモリ上のchromadbを使います。
- E5では、`query: ` と `passage: ` の接頭辞が必要です。
- 埋め込みモデルの上限（512トークン）を超える文書は、黙って切り捨てずにエラーにします。
- chromadbのメモリ上の領域は、同じプロセスの中で共有されます。そのため、使う側ごとにコレクション名を分けます。`benchmark.py` はuuidを使っています。
- 埋め込みモデルは必要になるまで読み込みません。`benchmark.py` は、RAGを初めて使うときに `rag_system` をimportします。
- コサイン類似度の値は、無関係な文どうしでも高く出ます（0.85程度）。絶対値ではなく、相対的に比べてください。

**RAGの例。** `support_rag.py`、`graph_rag.py`、`report_rag.py` は、どれも `RAGSystem` を使い、`llm_client.generate_text` でモデルを呼び出します。3つの例で使うモデルは、この関数のファイルの `MODEL` でまとめて決まり、エラーも同じ `UnusableResponseError` になります。どの例にも、サンプルデータで動く `main()` があります。
- `support_rag.py`: 検索した情報にない連絡先を書かないよう、プロンプトで指示しています。
- `graph_rag.py`: networkxで問い合わせ記録のつながりをたどります。
- `report_rag.py`: 先にpandasで数値を計算し、レポートの中で計算済みの値にない数字を検出します。

**料金。** `analysis.PRICING` には、モデルごとの料金と、それを確認した日付があります。新しいモデルを分析する前に、ここに追加してください。

## Gitの運用

- リモート: `fork` はユーザーのフォークで、`main` はこれを追跡しています。`origin` は書籍の元のリポジトリです。
- 変更は新しいブランチで行い、`fork` にpushして、`fork` の `main` へのPRで取り込みます。マージはマージコミットで行います。マージしたら `main` に切り替えてpullし、ブランチをローカルと `fork` の両方から削除します。
- コミットメッセージは、Conventional Commitsの形式で日本語で書きます（`refactor: …`、`docs: …`）。コードの変更と、それに合わせたREADMEの変更は、別々のコミットにします。
- `.gitignore` が `*` のため、`git add <パス>` は拒否されます。追跡済みのファイルの変更は `git add -u` でステージします。新しいファイルは `git add -f` が必要で、それまでは `git status` にも表示されません。
- README には `src/` のすべてのスクリプトの説明があります。コマンド、出力、動作を変えたときは、同じPRでREADMEも更新してください。

## やってはいけないこと

- `code/` のファイルを変更しない。書籍のコードブロックそのものです。直したい点があっても、`src/` 側に動く形で書きます。
- 頼まれない限り、`origin`（書籍の元のリポジトリ）へのpush、PRの作成、Issueの投稿をしない。
- `main` に直接コミットやpushをしない。必ずブランチを作り、`fork` へのPRで取り込みます。
- 頼まれない限り、PRをマージしない。
- `git add -A`、`git add .`、`git add -f <フォルダ>` をしない。ルートはvenvなので、`bin/`、`lib/`、`.venv/` や `.env` までコミットされます。追跡済みのファイルは `git add -u`、新しいファイルは `git add -f <ファイル名>` で1つずつ追加します。
- `results_*.csv`、`experiment_results.png`、`experiment.log` を退避せずに、`main_experiment.py` や `analysis.py` を再実行しない。どれもgitで管理していないため、上書きすると元に戻せません。
- `rag_system.EMBEDDING_REVISION` や `EMBEDDING_MODEL` を、理由なく変えない。検索結果が変わり、以前の結果と比べられなくなります。

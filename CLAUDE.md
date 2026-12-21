# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Companion code for the book 「LLMを『嘘つき』から『専門家』に変える技術 — Context Engineering実践入門」. It has two independent parts:

- `code/` — the book's code blocks, one file per block (`ch06-rag_block9.py`, …). They are illustrative and mostly do not run on their own. **Never edit them**; runnable versions live in `src/` and say which block they are based on in their module docstring.
- `src/` — runnable experiment code: a zero-context vs RAG benchmark, plus three RAG examples (support, graph, report).

The README's "5段階のコンテキスト戦略" and its findings describe the book's experiment. `src/` implements only two strategies, `zero` and `rag` (`custom_config.SUPPORTED_STRATEGIES`). `results/*.md` are reports about the book's experiment, not outputs of `src/`.

The README's quick-start line `python code/run_experiment.py` refers to a file that does not exist.

## Environment and commands

Use `.venv/bin/python` (Python 3.14). The repository root is itself also a venv (`bin/`, `lib/`, `pyvenv.cfg`), and its `.gitignore` is `*` — see Git below.

The API key comes from `ANTHROPIC_API_KEY` or a `.env` at the repository root. Run every command from the repository root: modules import each other by bare name (`from benchmark import ...`), which works because `python src/x.py` puts `src/` on `sys.path`. Output files go to the current directory.

```bash
.venv/bin/python src/access_test.py              # check the key and connection (1 API call)
.venv/bin/python src/main_experiment.py          # 2 models × zero/rag × 10 questions = 40 API calls
.venv/bin/python src/main_experiment.py --config my.json   # only the keys you want to change: models, context_strategies, top_k
.venv/bin/python src/analysis.py                 # local: summary, cost, experiment_results.png
.venv/bin/python src/parallel_experiment.py [--config my.json] [--max-concurrent N]   # prints a summary only, saves nothing
.venv/bin/python src/support_rag.py              # 2 API calls; graph_rag.py and report_rag.py make 1 each
PYTHONPATH=src .venv/bin/python my_script.py     # code that imports from src/
```

`main_experiment.py` **overwrites** `results_<model>.csv` and appends to `experiment.log`; `analysis.py` overwrites `experiment_results.png`. None of these are tracked by git, so copy them elsewhere before re-running if they need to be kept.

There are no tests and no `requirements.txt`, by design (see the README note). Ruff runs in the editor only and is not installed on the command line. Most modules have no `__main__` block; to check one, import it and call it.

If `load_dotenv()` is called from code piped on stdin (`python - <<EOF`), it raises `AssertionError`. Use `load_dotenv(".env")` there.

## Architecture

**Benchmark flow.** `main_experiment.py` reads `ExperimentConfig` (`custom_config.py`; unknown keys and bad values are rejected) and runs `ContextEngineeringBenchmark` (`benchmark.py`) over `test_dataset.py` (10 fictional documents and 10 questions) for each model and strategy, one model at a time. `parallel_experiment.ParallelBenchmark` reuses the same benchmark object. It validates input and retrieves documents first, then sends only the API calls in parallel through a thread pool. Results come back in question order.

**Scoring.** A score is the fraction of `expected['keywords']` found in the answer by `benchmark.contains_term`. That function normalizes with NFKC, lower-cases, removes thousands separators, and refuses partial number matches (`37日` does not match inside `137日`). `rag_impl.EvaluationMetrics` and `domain_evaluator.py` build on it.
- An answer is scored only if `stop_reason` is in `COMPLETE_STOP_REASONS`. Otherwise `UnusableResponseError` is raised and the row is kept with `score=None` and an `error`.
- Averages must skip `None` scores; `analysis.py` reports them as `unscored`.
- Because matching is by keyword, a zero-context answer can score by chance when a keyword is a common word, e.g. `火曜` / `木曜` in q07.

**Retrieval.** `rag_system.RAGSystem` uses `intfloat/multilingual-e5-small`, pinned to `EMBEDDING_REVISION`, with an in-memory chromadb.
- E5 needs the `query: ` and `passage: ` prefixes.
- Documents over the model's 512-token limit are rejected rather than silently truncated.
- chromadb's in-memory store is shared within a process, so each user picks its own collection name. `benchmark.py` uses a uuid.
- The model loads lazily: `benchmark.py` imports `rag_system` only when RAG is first used.
- Raw cosine similarities are high even for unrelated text (about 0.85), so compare them relative to each other, not as absolute values.

**RAG examples.** `support_rag.py`, `graph_rag.py` and `report_rag.py` each wrap `RAGSystem` and call the model through `llm_client.generate_text`. That function holds the single `MODEL` setting for all three and raises the same `UnusableResponseError`. Each has a `main()` with sample data.
- `support_rag.py`: its prompt forbids contact details that are not in the retrieved text.
- `graph_rag.py`: follows ticket links with networkx.
- `report_rag.py`: computes figures with pandas first, then flags numbers in the report that are not among them.

**Costs.** `analysis.PRICING` holds per-model prices with the date they were checked. Add an entry there before analysing a new model.

## Git workflow

- Remotes: `fork` is the user's fork, which `main` tracks. `origin` is the upstream book repository, so never push or open PRs there unless asked.
- Changes go on a new branch, are pushed to `fork`, and land through a PR into `fork`'s `main`, merged with a merge commit. Afterwards, switch to `main`, pull, and delete the branch locally and on `fork`.
- Commit messages follow Conventional Commits, written in Japanese (`refactor: …`, `docs: …`). Code and the matching README change go in separate commits.
- `.gitignore` is `*`, so `git add <path>` refuses files. Stage changes to tracked files with `git add -u`. A new file needs `git add -f`, and it will not appear in `git status` until then.
- The README documents every script in `src/`. Update it in the same PR when commands, outputs or behaviour change.

import glob
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager

RESULTS_PATTERN = 'results_*.csv'
PLOT_PATH = 'experiment_results.png'
GROUP_KEYS = ['model', 'context_type']
TOKEN_COLUMNS = ['input_tokens', 'output_tokens']
JAPANESE_FONTS = [
    'Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic',
    'Hiragino Sans', 'Yu Gothic', 'Meiryo',
]
# 100万トークンあたりの米ドル（2026年12月20日に確認）
# https://platform.claude.com/docs/en/about-claude/pricing
PRICING = {
    'claude-haiku-5-5': {'input': 0.10, 'output': 0.50},
    'claude-sonnet-5-5': {'input': 2.00, 'output': 10.00},
}
# 入力がしきい値を超えるリクエストに、全体として適用される料金
LONG_PROMPT_PRICING = {
    'claude-haiku-5-5': {'threshold': 100_000, 'input': 0.50, 'output': 2.50},
}


def load_results(paths: list[str]) -> pd.DataFrame:
    """1つ以上の結果CSVをまとめて読み込む"""
    if not paths:
        raise FileNotFoundError(f"no result files found ({RESULTS_PATTERN})")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def analyze_results(df: pd.DataFrame, plot_path: str = PLOT_PATH) -> None:
    # 基本統計（mean/stdは採点できた分だけで計算される）
    summary = df.groupby(GROUP_KEYS)['score'].agg(
        mean='mean', std='std', scored='count', total='size'
    )
    summary['unscored'] = summary['total'] - summary['scored']
    print("実験結果サマリー:")
    print(summary.round(3))
    comparison = compare_contexts(df)
    if comparison is not None:
        print("\nRAG適用による変化（difference: 点数の差、relative_pct: 増減率%）:")
        print(comparison.round(3))
    save_plot(df, plot_path)
    print(f"\nグラフを保存しました: {plot_path}")


def compare_contexts(df: pd.DataFrame) -> pd.DataFrame | None:
    """モデルごとにゼロコンテキストとRAGの平均点を比べる"""
    means = df.pivot_table(
        values='score', index='model', columns='context_type', aggfunc='mean'
    )
    if not {'zero', 'rag'} <= set(means.columns):
        return None
    difference = means['rag'] - means['zero']
    return means[['zero', 'rag']].assign(
        difference=difference,
        # 基準が0点だと増減率は定義できないので、欠損値にする
        relative_pct=difference / means['zero'].where(means['zero'] > 0) * 100
    )


def save_plot(df: pd.DataFrame, plot_path: str) -> None:
    """平均を棒、1件ごとの点数を点で描く"""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in JAPANESE_FONTS if name in installed]
    if not fonts:
        print("Warning: no Japanese font found; labels may not render")
    style = {
        'data': df, 'x': 'model', 'y': 'score', 'hue': 'context_type',
        # 比較の基準になるzeroを左に置く
        'hue_order': sorted(df['context_type'].unique(), key=lambda t: (t != 'zero', t)),
    }
    with plt.rc_context({'font.family': [*fonts, 'sans-serif']}):
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(**style, errorbar=None, alpha=0.5, ax=ax)
        sns.stripplot(**style, dodge=True, legend=False,
                      edgecolor='black', linewidth=0.5, ax=ax)
        ax.set_title('モデル別・コンテキスト別性能比較（棒: 平均、点: 各回答）')
        ax.set_ylim(-0.05, 1.05)
        sns.move_legend(ax, 'upper left', bbox_to_anchor=(1, 1))
        fig.tight_layout()
        fig.savefig(plot_path, dpi=300)
        plt.close(fig)


def calculate_cost(model: str, input_tokens: float, output_tokens: float) -> float:
    """1リクエストの料金（米ドル）"""
    if model not in PRICING:
        raise ValueError(f"no pricing for model {model!r}; add it to PRICING")
    price = PRICING[model]
    long_prompt = LONG_PROMPT_PRICING.get(model)
    if long_prompt and input_tokens > long_prompt['threshold']:
        price = long_prompt
    return (input_tokens * price['input'] + output_tokens * price['output']) / 1_000_000


def cost_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """実際のトークン数から料金を計算する（元のdfは変更しない）"""
    missing = [column for column in TOKEN_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}; rerun the experiment to record them")
    billed = df.dropna(subset=TOKEN_COLUMNS)
    if billed.empty:
        raise ValueError("no rows have token counts; rerun the experiment to record them")
    if len(billed) < len(df):
        print(f"Warning: {len(df) - len(billed)} rows without token counts were excluded")
    billed = billed.assign(cost=[
        calculate_cost(*row)
        for row in billed[['model', *TOKEN_COLUMNS]].itertuples(index=False, name=None)
    ])
    summary = billed.groupby(GROUP_KEYS).agg(
        input_tokens=('input_tokens', 'sum'),
        output_tokens=('output_tokens', 'sum'),
        mean_cost=('cost', 'mean'),
        total_cost=('cost', 'sum'),
        mean_score=('score', 'mean'),
        total_score=('score', 'sum')
    )
    # ROI: 採点できなかった回答の料金も、費用に含める
    summary['score_per_dollar'] = summary['total_score'] / summary['total_cost']
    return summary.drop(columns='total_score')


def main() -> None:
    paths = sys.argv[1:] or sorted(glob.glob(RESULTS_PATTERN))
    df = load_results(paths)
    print(f"{len(paths)}ファイル、{len(df)}件を読み込みました\n")
    analyze_results(df)
    print("\nコスト分析（米ドル）:")
    try:
        print(cost_analysis(df).round(6).to_string())
    except ValueError as e:
        print(f"スキップしました: {e}")


if __name__ == "__main__":
    main()

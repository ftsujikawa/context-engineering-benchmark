# access_test.py
"""APIキーと接続を確認する（実行すると、APIを1回呼び出す）"""
import os
import sys

import anthropic
from dotenv import load_dotenv

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 1024


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        sys.exit(
            "接続失敗: ANTHROPIC_API_KEY が設定されていません。"
            "環境変数か .env ファイルに設定してください。"
        )
    client = anthropic.Anthropic(api_key=api_key)
    try:
        message = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": "Hello! Please respond briefly."}]
        )
    except anthropic.APIError as e:
        sys.exit(f"接続失敗: {type(e).__name__}: {e}")
    text = "".join(block.text for block in message.content if block.type == "text")
    if not text or message.stop_reason != "end_turn":
        sys.exit(
            "接続はできましたが、完全な回答を得られませんでした"
            f"（stop_reason={message.stop_reason}）。"
        )
    print(f"接続成功（{MODEL}）: {text}")


if __name__ == "__main__":
    main()

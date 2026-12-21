# custom_config.py
"""実験の設定

使用例:
    config = ExperimentConfig()
    config.config["models"] = ["claude-haiku-5-5"]
    config.save_config("my_experiment_config.json")

保存した設定での実行:
    python main_experiment.py --config my_experiment_config.json
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

SUPPORTED_STRATEGIES = ("zero", "rag")


class ExperimentConfig:
    """実験に反映される設定だけを扱う（未知の項目はエラーにする）"""

    def __init__(self, config_file: Optional[str] = None):
        overrides = {} if config_file is None else self._load(config_file)
        # ファイルに書かれていない項目は既定値で補う
        self.config = {**self._default_config(), **overrides}
        self.validate()

    @staticmethod
    def _default_config() -> Dict[str, Any]:
        return {
            "models": ["claude-haiku-5-5", "claude-sonnet-5-5"],
            "context_strategies": ["zero", "rag"],
            "top_k": 3
        }

    @staticmethod
    def _load(config_file: str) -> Dict[str, Any]:
        try:
            loaded = json.loads(Path(config_file).read_text(encoding='utf-8-sig'))
        except ValueError as e:  # 文字コードやJSONの誤り
            raise ValueError(f"failed to load {config_file}: {e}") from e
        if not isinstance(loaded, dict):
            raise ValueError(f"{config_file} must contain a JSON object")
        return loaded

    def validate(self) -> None:
        """設定の誤りを、API料金が発生する前に検出する"""
        known = self._default_config().keys()
        unknown = sorted(self.config.keys() - known)
        missing = sorted(known - self.config.keys())
        if unknown or missing:
            raise ValueError(
                f"invalid settings: unknown {unknown}, missing {missing} "
                f"(available: {sorted(known)})"
            )
        self._validate_names("models")
        self._validate_names("context_strategies")
        unsupported = [
            name for name in self.config["context_strategies"]
            if name not in SUPPORTED_STRATEGIES
        ]
        if unsupported:
            raise ValueError(
                f"unsupported context_strategies {unsupported} "
                f"(available: {list(SUPPORTED_STRATEGIES)})"
            )
        top_k = self.config["top_k"]
        if type(top_k) is not int or top_k < 1:  # boolはintの一種なので除く
            raise ValueError(f"top_k must be an integer of 1 or more, got {top_k!r}")

    def _validate_names(self, key: str) -> None:
        names = self.config[key]
        if not isinstance(names, list) or not names:
            raise ValueError(f"{key} must be a non-empty list, got {names!r}")
        if not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError(f"{key} must contain only non-empty strings, got {names!r}")
        if len(set(names)) != len(names):
            raise ValueError(f"{key} has duplicates: {names!r}")

    def get_models(self) -> List[str]:
        return self.config["models"]

    def get_context_strategies(self) -> List[str]:
        return self.config["context_strategies"]

    def get_top_k(self) -> int:
        return self.config["top_k"]

    def save_config(self, file_path: str) -> None:
        # 誤った設定で既存のファイルを壊さないよう、書き込む前に確かめる
        self.validate()
        text = json.dumps(self.config, indent=2, ensure_ascii=False)
        Path(file_path).write_text(text + "\n", encoding='utf-8')

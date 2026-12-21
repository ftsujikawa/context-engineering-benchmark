# monitoring.py
import logging
import threading
import time
from typing import Optional

import psutil

PROGRESS_INTERVAL = 100
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"


class ExperimentMonitor:
    """実験の経過とAPI呼び出しをログファイルに追記する（複数スレッドから使える）"""

    def __init__(self, log_file: str = "experiment.log"):
        # 登録されない専用のロガーを使い、他のライブラリや他の監視のログと混ざらないようにする
        self.logger = logging.Logger("experiment_monitor", level=logging.INFO)
        self._handler = logging.FileHandler(log_file, encoding="utf-8")
        self._handler.setFormatter(logging.Formatter(LOG_FORMAT))
        self.logger.addHandler(self._handler)
        self._lock = threading.Lock()
        self.start_time: Optional[float] = None
        self.api_calls = 0
        self.errors = 0

    def start_experiment(self, experiment_name: str) -> None:
        """実験開始（回数は0に戻る）"""
        with self._lock:
            self.start_time = time.perf_counter()
            self.api_calls = 0
            self.errors = 0
            memory_gb = psutil.virtual_memory().total / 1e9
            self.logger.info(f"Starting experiment: {experiment_name}")
            self.logger.info(
                f"System info - CPU: {psutil.cpu_count()}, Memory: {memory_gb:.1f}GB"
            )

    def log_api_call(self, model: str, success: bool, response_time: float,
                     error: Optional[str] = None) -> None:
        """API呼び出しのログ（error: 失敗した理由）"""
        with self._lock:
            self._elapsed()  # 開始前なら、回数を変える前にエラーにする
            self.api_calls += 1
            message = (
                f"API call - Model: {model}, Success: {success}, "
                f"Time: {response_time:.2f}s"
            )
            if success:
                self.logger.info(message)
            else:
                self.errors += 1
                # 1件が1行に収まるよう、理由に含まれる改行は空白にする
                reason = f", Error: {' '.join(str(error).split())}" if error else ""
                self.logger.warning(message + reason)
            if self.api_calls % PROGRESS_INTERVAL == 0:
                self._log_progress()

    def finish_experiment(self) -> None:
        """実験終了"""
        with self._lock:
            self.logger.info(f"Experiment completed in {self._elapsed():.1f}s")
            self.logger.info(
                f"Total API calls: {self.api_calls}, Errors: {self.errors}"
            )
            self.start_time = None
            # 次の実験を始めると、同じファイルが自動で開き直される
            self._handler.close()

    def _log_progress(self) -> None:
        """進捗の記録"""
        error_rate = self.errors / self.api_calls * 100
        self.logger.info(
            f"Progress - Calls: {self.api_calls}, "
            f"Elapsed: {self._elapsed():.1f}s, "
            f"Error rate: {error_rate:.1f}%"
        )

    def _elapsed(self) -> float:
        if self.start_time is None:
            raise RuntimeError("start_experiment() must be called first")
        return time.perf_counter() - self.start_time

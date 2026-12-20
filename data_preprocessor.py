# data_preprocessor.py
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Union

# BOM付きのUTF-8も、BOMなしと同じように読める
ENCODING = 'utf-8-sig'
PARAGRAPH_BREAK = re.compile(r'\n\s*\n')
KEYWORD_SEPARATOR = re.compile(r'[|｜]')


class DataPreprocessor:
    def __init__(self):
        self.supported_formats = ['.txt', '.json', '.csv', '.md']

    def load_documents(self, data_path: Union[str, Path]) -> List[str]:
        """様々な形式の文書を読み込み

        フォルダを渡すと、対応する形式のファイルを下の階層まで読む。
        隠しファイルと隠しフォルダは、秘密情報が混ざるおそれがあるため読まない。
        """
        path = Path(data_path)
        if path.is_dir():
            files = self._find_files(path)
        elif path.is_file():
            self._validate_single_file(path)
            files = [path]
        else:
            raise FileNotFoundError(f"no such file or directory: {path}")
        documents = [doc for file in files for doc in self._load_single_file(file)]
        if not documents:
            raise ValueError(f"no documents found in {path}")
        return documents

    def _find_files(self, root: Path) -> List[Path]:
        """対応する形式のファイルを、常に同じ順番で返す"""
        return sorted(
            path for path in root.rglob('*')
            if path.is_file()
            and path.suffix.lower() in self.supported_formats
            and not any(part.startswith('.') for part in path.relative_to(root).parts)
        )

    def _validate_single_file(self, path: Path) -> None:
        if path.name.startswith('.'):
            raise ValueError(f"hidden files are not loaded: {path}")
        if path.suffix.lower() not in self.supported_formats:
            raise ValueError(
                f"unsupported format: {path} (supported: {self.supported_formats})"
            )

    def _load_single_file(self, file_path: Path) -> List[str]:
        """単一ファイルの読み込み"""
        loaders = {'.json': self._load_json, '.csv': self._load_csv}
        loader = loaders.get(file_path.suffix.lower(), self._load_text)
        try:
            return loader(file_path)
        except (ValueError, csv.Error) as e:  # 文字コードやJSONの誤りもValueError
            raise ValueError(f"failed to load {file_path}: {e}") from e

    def _load_text(self, file_path: Path) -> List[str]:
        """テキストとMarkdownの処理（空行で区切った段落を1文書にする）"""
        paragraphs = PARAGRAPH_BREAK.split(file_path.read_text(encoding=ENCODING))
        return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]

    def _load_csv(self, file_path: Path) -> List[str]:
        """CSV形式の処理（1行目を列名とし、以降の1行を1文書にする）"""
        with open(file_path, 'r', encoding=ENCODING, newline='') as f:
            rows = [row for row in csv.reader(f, strict=True) if row]
        if not rows:
            return []
        header, *records = rows
        for number, record in enumerate(records, start=1):
            if len(record) != len(header):
                raise ValueError(
                    f"record {number} has {len(record)} columns, expected {len(header)}"
                )
        documents = [self._format_fields(dict(zip(header, record))) for record in records]
        return [doc for doc in documents if doc]

    def _load_json(self, file_path: Path) -> List[str]:
        """JSON形式の処理（配列は1要素、辞書は1項目を1文書にする）"""
        data = json.loads(file_path.read_text(encoding=ENCODING))
        if isinstance(data, list):
            documents = [
                self._format_fields(item) if isinstance(item, dict)
                else self._format_value(item)
                for item in data
            ]
        elif isinstance(data, dict):
            documents = [self._format_fields({key: value}) for key, value in data.items()]
        else:
            documents = [self._format_value(data)]
        return [doc for doc in documents if doc]

    def _format_fields(self, fields: Dict[str, Any]) -> str:
        """「項目名: 値」を1行ずつ並べる（値が空の項目は省く）"""
        formatted = {key: self._format_value(value) for key, value in fields.items()}
        return "\n".join(f"{key}: {value}" for key, value in formatted.items() if value)

    @staticmethod
    def _format_value(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return json.dumps(value, ensure_ascii=False)

    def create_test_cases(self, questions_file: Union[str, Path],
                          expected_file: Union[str, Path]) -> List[Dict]:
        """自社のQ&Aデータからテストケース作成

        questions_fileは1行に1問、expected_fileは同じ行に、その質問の
        キーワードを「|」で区切って書く（例: 7419|37日）。
        """
        questions = self._read_lines(questions_file)
        answers = self._read_lines(expected_file)
        if len(questions) != len(answers):
            raise ValueError(
                f"line counts differ: {len(questions)} questions, {len(answers)} answers"
            )
        return [
            {
                'id': f'custom_{i:03d}',
                'prompt': question,
                'expected': {'keywords': self._parse_keywords(answer, i + 1)},
                'domain': 'custom'
            }
            for i, (question, answer) in enumerate(zip(questions, answers))
        ]

    @staticmethod
    def _read_lines(file_path: Union[str, Path]) -> List[str]:
        """行を読み込む（空行があると組み合わせがずれるため、末尾以外は認めない）"""
        text = Path(file_path).read_text(encoding=ENCODING).rstrip()
        if not text:
            raise ValueError(f"{file_path} is empty")
        lines = [line.strip() for line in text.split('\n')]
        blank = [number for number, line in enumerate(lines, start=1) if not line]
        if blank:
            raise ValueError(f"{file_path} has blank lines: {blank}")
        return lines

    @staticmethod
    def _parse_keywords(answer: str, line_number: int) -> List[str]:
        keywords = [keyword.strip() for keyword in KEYWORD_SEPARATOR.split(answer)]
        if not all(keywords):
            raise ValueError(f"line {line_number} of answers has an empty keyword: {answer!r}")
        return keywords

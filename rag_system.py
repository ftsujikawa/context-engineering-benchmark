import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
# 配布元の更新で検索結果が変わらないよう、モデルの版を固定する
EMBEDDING_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
# E5系モデルは、質問と文書に別々の接頭辞を付ける前提で学習されている
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class RAGSystem:
    def __init__(self):
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL, revision=EMBEDDING_REVISION
        )
        self.chroma_client = chromadb.Client(Settings(anonymized_telemetry=False))
        self.collection = None

    def build_knowledge_base(self, documents: list[str],
                             collection_name: str = "knowledge") -> None:
        """知識ベースの構築（同名のコレクションがあれば作り直す）

        chromadbのインメモリ領域は同じプロセス内で共有される。複数の
        RAGSystemを同時に使う場合は、collection_nameを分けること。
        """
        self.validate_documents(documents)
        passages = [PASSAGE_PREFIX + doc for doc in documents]
        self._check_token_limit(passages)
        # 埋め込みに失敗しても既存のコレクションを失わないよう、先に計算する
        embeddings = self._embed(passages)
        try:
            self.chroma_client.delete_collection(name=collection_name)
        except NotFoundError:
            pass  # 初回は削除対象がない
        self.collection = self.chroma_client.create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}}
        )
        batch_size = self.chroma_client.get_max_batch_size()
        for start in range(0, len(documents), batch_size):
            batch = list(documents[start:start + batch_size])
            self.collection.add(
                embeddings=embeddings[start:start + batch_size],
                documents=batch,
                ids=[f"doc_{start + i}" for i in range(len(batch))]
            )

    def search(self, query: str, top_k: int = 3,
               min_similarity: float | None = None) -> list[str]:
        """セマンティック検索（min_similarity未満の文書は除く）"""
        return [
            doc for doc, similarity in self.search_with_scores(query, top_k)
            if min_similarity is None or similarity >= min_similarity
        ]

    def search_with_scores(self, query: str,
                           top_k: int = 3) -> list[tuple[str, float]]:
        """(文書, コサイン類似度) を類似度の高い順に返す"""
        if self.collection is None:
            raise RuntimeError("build_knowledge_base() must be called before search")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        results = self.collection.query(
            query_embeddings=self._embed([QUERY_PREFIX + query]),
            n_results=top_k,
            include=["documents", "distances"]
        )
        return [
            (doc, 1 - distance)
            for doc, distance in zip(results["documents"][0], results["distances"][0])
        ]

    def build_context(self, relevant_docs: list[str]) -> str:
        """検索結果からコンテキストを構築"""
        if not relevant_docs:
            return ""
        numbered = "\n\n".join(
            f"{i}. {doc}" for i, doc in enumerate(relevant_docs, start=1)
        )
        return (
            f"参考情報:\n{numbered}\n\n"
            "上記の情報を参考にして、以下の質問に答えてください。\n"
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self.embedding_model.encode(texts, normalize_embeddings=True).tolist()

    def _check_token_limit(self, passages: list[str]) -> None:
        """上限を超えた部分は黙って切り捨てられ検索できないため、事前に検出する"""
        limit = self.embedding_model.max_seq_length
        token_ids = self.embedding_model.tokenizer(passages, verbose=False)["input_ids"]
        too_long = [
            f"#{i} ({len(ids)} tokens)"
            for i, ids in enumerate(token_ids) if len(ids) > limit
        ]
        if too_long:
            raise ValueError(
                f"documents exceed the {limit}-token limit; "
                f"split them first: {', '.join(too_long)}"
            )

    @staticmethod
    def validate_documents(documents: list[str]) -> None:
        """文字列を直接渡すと1文字ずつ文書扱いになるため、事前に検出する"""
        if not isinstance(documents, (list, tuple)) or not documents:
            raise ValueError("documents must be a non-empty list of strings")
        if not all(isinstance(doc, str) and doc.strip() for doc in documents):
            raise ValueError("documents must contain only non-empty strings")

import os
import pickle
import jieba
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any


class BM25Store:
    def __init__(self, save_path: str = "data/bm25_index.pkl"):
        self.save_path = save_path
        self.bm25 = None
        self.corpus_metadata: List[Dict[str, Any]] = []  # 文档切块
        self.corpus_tokens: List[List[str]] = []  # 分词

        # 启动时尝试加载已有的索引
        self.load()

    def _tokenize(self, text: str) -> List[str]:
        """使用 jieba 进行中文分词"""
        return list(jieba.cut_for_search(text))

    def add_documents(self, chunks: List[Dict[str, Any]]):
        """添加新文档并重建索引"""
        for chunk in chunks:
            text = chunk.get("content", "")
            tokens = self._tokenize(text)
            self.corpus_tokens.append(tokens)
            self.corpus_metadata.append(chunk)

        # 重新初始化 BM25
        self.bm25 = BM25Okapi(self.corpus_tokens)
        self.save()

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """检索并返回带分数的文档"""
        if not self.bm25:
            return []

        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # 将得分与元数据结合并排序
        results = []
        for i, score in enumerate(scores):
            if score > 0:
                doc = self.corpus_metadata[i].copy()
                doc["bm25_score"] = score
                results.append(doc)

        # 按分数降序排列并截取 Top-K
        results = sorted(results, key=lambda x: x["bm25_score"], reverse=True)
        return results[:top_k]

    def save(self):
        """持久化保存到本地文件"""
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        with open(self.save_path, "wb") as f:
            pickle.dump(
                {
                    "corpus_tokens": self.corpus_tokens,
                    "corpus_metadata": self.corpus_metadata,
                },
                f,
            )

    def load(self):
        """从本地加载索引"""
        if os.path.exists(self.save_path):
            with open(self.save_path, "rb") as f:
                data = pickle.load(f)
                self.corpus_tokens = data["corpus_tokens"]
                self.corpus_metadata = data["corpus_metadata"]
                if self.corpus_tokens:
                    self.bm25 = BM25Okapi(self.corpus_tokens)

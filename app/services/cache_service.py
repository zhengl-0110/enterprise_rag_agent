import hashlib
from typing import Optional, Any

# 全局字典，完美模拟独立部署的 Redis 实例（保证跨模块调用时数据互通）
_REDIS_MOCK_DB = {}


class CacheService:
    def __init__(self):
        self.db = _REDIS_MOCK_DB

    def _generate_md5_key(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    # ================= L1: Exact Match 缓存 =================
    def get_exact_match(self, query: str) -> Optional[dict]:
        return self.db.get(f"l1_exact:{self._generate_md5_key(query)}")

    def set_exact_match(self, query: str, response: dict):
        self.db[f"l1_exact:{self._generate_md5_key(query)}"] = response
        print(f"💾 [Cache L1] 写入端到端缓存: '{query}'")

    # ================= L2: 精排结果缓存 (你指出的缺失部分) =================
    def get_rerank_docs(self, query: str) -> Optional[list]:
        return self.db.get(f"l2_rerank:{self._generate_md5_key(query)}")

    def set_rerank_docs(self, query: str, docs: list):
        self.db[f"l2_rerank:{self._generate_md5_key(query)}"] = docs
        print(f"💾 [Cache L2] 写入精排文档缓存，目标搜索词: '{query}'")

    # ================= L3: Embedding 向量缓存 =================
    def get_embedding(self, text: str) -> Optional[list]:
        return self.db.get(f"l3_emb:{self._generate_md5_key(text)}")

    def set_embedding(self, text: str, embedding: list):
        self.db[f"l3_emb:{self._generate_md5_key(text)}"] = embedding

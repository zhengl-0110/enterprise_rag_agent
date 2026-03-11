import uuid
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ParentChildChunker:
    def __init__(
        self,
        parent_chunk_size: int = 1000,
        parent_chunk_overlap: int = 100,
        child_chunk_size: int = 250,
        child_chunk_overlap: int = 50,
    ):
        # 父块切分器（大文本，提供上下文）
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""],
        )
        # 子块切分器（小文本，用于精准向量匹配）
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""],
        )

    def process_document(self, text: str, source_name: str) -> Dict[str, List[Dict]]:
        """
        处理单篇文档，返回父块和关联的子块
        """
        parent_chunks = []
        child_chunks = []

        # 1. 先切分出父块
        raw_parents = self.parent_splitter.split_text(text)

        for parent_text in raw_parents:
            # 为每个父块生成全局唯一 ID
            parent_id = str(uuid.uuid4())

            parent_chunks.append(
                {
                    "chunk_id": parent_id,
                    "content": parent_text,
                    "metadata": {"source": source_name, "type": "parent"},
                }
            )

            # 2. 在当前父块的基础上，切分出子块
            raw_children = self.child_splitter.split_text(parent_text)
            for child_text in raw_children:
                child_id = str(uuid.uuid4())
                child_chunks.append(
                    {
                        "chunk_id": child_id,
                        "parent_id": parent_id,  # 核心：绑定父块ID
                        "content": child_text,
                        "metadata": {"source": source_name, "type": "child"},
                    }
                )

        return {"parents": parent_chunks, "children": child_chunks}


# --- 测试切分效果 ---
if __name__ == "__main__":
    sample_text = (
        "人工智能（AI）是计算机科学的一个分支。它致力于创造能够执行需要人类智能的任务的系统。\n\n"
        * 10
    )  # 模拟长文本

    # 修复：同时设置正确的 overlap（确保 overlap < size）
    chunker = ParentChildChunker(
        parent_chunk_size=100,
        parent_chunk_overlap=20,  # 小于 100 即可
        child_chunk_size=30,
        child_chunk_overlap=10,  # 小于 30 即可
    )
    result = chunker.process_document(sample_text, source_name="AI_Intro.txt")

    print(f"生成了 {len(result['parents'])} 个父块, {len(result['children'])} 个子块")
    print("第一个子块示例:", result["children"][0])

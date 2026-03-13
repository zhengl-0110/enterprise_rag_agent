import io
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from fastapi import APIRouter, UploadFile, File, HTTPException
import os
import pickle

from app.utils.chunker import ParentChildChunker
from app.db.bm25_store import BM25Store
from app.db.chroma_client import VectorStore

router = APIRouter()
chunker = ParentChildChunker()
bm25_store = BM25Store()
vector_store = VectorStore()

# === 新增：持久化父块存储逻辑 ===
PARENT_DB_PATH = "data/parent_db.pkl"


def load_parent_db() -> dict:
    if os.path.exists(PARENT_DB_PATH):
        with open(PARENT_DB_PATH, "rb") as f:
            return pickle.load(f)
    return {}


def save_parent_db(db: dict):
    os.makedirs(os.path.dirname(PARENT_DB_PATH), exist_ok=True)
    with open(PARENT_DB_PATH, "wb") as f:
        pickle.dump(db, f)


# 启动时加载
parent_db = load_parent_db()


def extract_text_from_file(file_content: bytes, filename: str) -> str:
    text = ""
    if filename.endswith(".txt"):
        text = file_content.decode("utf-8")
    elif filename.endswith(".pdf"):
        pdf_doc = fitz.open(stream=file_content, filetype="pdf")
        for page in pdf_doc:
            text += page.get_text()
    elif filename.endswith(".docx"):
        doc = DocxDocument(io.BytesIO(file_content))
        for para in doc.paragraphs:
            text += para.text + "\n"
    else:
        raise ValueError("不支持的文件格式")
    return text


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith((".txt", ".pdf", ".docx")):
        raise HTTPException(status_code=400, detail="仅支持 txt, pdf, docx 文件")

    try:
        content = await file.read()
        text = extract_text_from_file(content, file.filename)

        chunks_data = chunker.process_document(text, source_name=file.filename)
        parents = chunks_data["parents"]
        children = chunks_data["children"]

        # 1. 存储父块并持久化到本地
        for parent in parents:
            parent_db[parent["chunk_id"]] = parent["content"]
        save_parent_db(parent_db)  # <-- 核心：存入硬盘

        # 2. 子块入库
        bm25_store.add_documents(children)
        vector_store.add_documents(children)

        return {
            "status": "success",
            "filename": file.filename,
            "message": f"处理完成。生成了 {len(parents)} 个父块, {len(children)} 个子块。已更新 BM25 与向量库。",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

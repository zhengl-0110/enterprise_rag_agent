import io
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.utils.chunker import ParentChildChunker
from app.db.bm25_store import BM25Store
from app.db.chroma_client import VectorStore

router = APIRouter()
chunker = ParentChildChunker()

# 实例化数据库客户端 (这应该放在 dependencies 中，为了 Day 1 直观演示先放在这里)
bm25_store = BM25Store()
vector_store = VectorStore()

# 模拟一个简单的内存字典，用于存储父块 (Parent Chunks)
# 生产环境中应存入 Redis、MongoDB 或关系型数据库
parent_db = {}


def extract_text_from_file(file_content: bytes, filename: str) -> str:
    """支持多格式文档文本提取"""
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
    """完整链路：解析 -> 切分 -> BM25入库 -> 向量化入库"""
    if not file.filename.endswith((".txt", ".pdf", ".docx")):
        raise HTTPException(status_code=400, detail="仅支持 txt, pdf, docx 文件")

    try:
        content = await file.read()

        # 1. 提取文本 (包含 PDF/Word 支持)
        text = extract_text_from_file(content, file.filename)

        # 2. 父子块切分
        chunks_data = chunker.process_document(text, source_name=file.filename)
        parents = chunks_data["parents"]
        children = chunks_data["children"]

        # 3. 父块存储 (为了后续 RAG 组装 Prompt 时提取大上下文)
        for parent in parents:
            parent_db[parent["chunk_id"]] = parent["content"]

        # 4. 稀疏索引 (BM25) 入库，存入子块用于精确匹配
        bm25_store.add_documents(children)

        # 5. 稠密索引 (Vector) 入库，调用 Embedding API
        # 注意：如果你没有配置真实的 API KEY，这里执行会抛出 API 鉴权错误
        vector_store.add_documents(children)

        return {
            "status": "success",
            "filename": file.filename,
            "message": f"处理完成。生成了 {len(parents)} 个父块, {len(children)} 个子块。已更新 BM25 与向量库。",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

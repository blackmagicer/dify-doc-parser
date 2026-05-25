"""
多Agent文档解析统一服务 — 端口 8000
支持两种模式:
  1. 直接上传文件 (multipart/form-data) — 测试用
  2. 传入 file_url 自动下载 (JSON) — Dify HTTP节点用
"""
from fastapi import FastAPI, UploadFile, File, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pdfplumber
from docx import Document
from PIL import Image
import io, re, httpx

app = FastAPI(title="多Agent文档解析服务", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── 通用 ──
class TableData(BaseModel):
    headers: list[str]
    rows: list[list[str]]

class KeyInfo(BaseModel):
    dates: list[str] = []
    amounts: list[str] = []
    phone_numbers: list[str] = []


async def _download(url: str) -> bytes:
    """从URL下载文件内容"""
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.get(url)
        r.raise_for_status()
        return r.content


def _extract_key_info(text: str) -> KeyInfo:
    return KeyInfo(
        dates=list(set(re.findall(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}', text))),
        amounts=list(set(re.findall(r'[\d,]+\.?\d*\s*(?:元|万|美元|CNY|USD)', text))),
        phone_numbers=list(set(re.findall(r'1[3-9]\d{9}', text))),
    )


# ═══════════ PDF 解析 ═══════════

class PDFResult(BaseModel):
    status: str = "success"
    file_name: str
    page_count: int
    text: str
    tables: list[TableData]
    key_info: KeyInfo

class PDFRequest(BaseModel):
    file_url: str = Field(description="文件的下载URL（Dify传递）")

@app.post("/parse_pdf")
async def parse_pdf(payload: PDFRequest):
    """通过URL下载PDF并解析（Dify HTTP节点用）"""
    content = await _download(payload.file_url)
    return _parse_pdf_bytes(content, "document.pdf")

@app.post("/parse_pdf_upload")
async def parse_pdf_upload(file: UploadFile = File(...)):
    """直接上传PDF并解析（测试用）"""
    content = await file.read()
    return _parse_pdf_bytes(content, file.filename or "unknown")

def _parse_pdf_bytes(content: bytes, filename: str) -> PDFResult:
    all_text: list[str] = []
    all_tables: list[TableData] = []

    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                all_text.append(text)
            for table in page.extract_tables():
                if table and len(table) > 0:
                    headers = [str(h or "") for h in table[0]]
                    rows = [[str(c or "") for c in row] for row in table[1:]]
                    all_tables.append(TableData(headers=headers, rows=rows))

    full_text = "\n".join(all_text)
    return PDFResult(
        file_name=filename,
        page_count=len(pdf.pages),
        text=full_text,
        tables=all_tables,
        key_info=_extract_key_info(full_text),
    )


# ═══════════ Word 解析 ═══════════

class WordResult(BaseModel):
    status: str = "success"
    file_name: str
    paragraphs: list[str]
    tables: list[TableData]
    full_text: str
    key_info: KeyInfo

class WordRequest(BaseModel):
    file_url: str = Field(description="文件的下载URL")

@app.post("/parse_word")
async def parse_word(payload: WordRequest):
    content = await _download(payload.file_url)
    return _parse_word_bytes(content, "document.docx")

@app.post("/parse_word_upload")
async def parse_word_upload(file: UploadFile = File(...)):
    content = await file.read()
    return _parse_word_bytes(content, file.filename or "unknown")

def _parse_word_bytes(content: bytes, filename: str) -> WordResult:
    doc = Document(io.BytesIO(content))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    all_tables: list[TableData] = []
    for table in doc.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        all_tables.append(TableData(headers=headers, rows=data_rows))

    full_text = "\n".join(paragraphs)
    return WordResult(
        file_name=filename,
        paragraphs=paragraphs,
        tables=all_tables,
        full_text=full_text,
        key_info=_extract_key_info(full_text),
    )


# ═══════════ OCR 识别 ═══════════

class OCRResult(BaseModel):
    status: str = "success"
    file_name: str
    full_text: str
    image_size: list[int]

class OCRRequest(BaseModel):
    file_url: str = Field(description="图片的下载URL")

@app.post("/parse_ocr")
async def parse_ocr(payload: OCRRequest):
    content = await _download(payload.file_url)
    return _ocr_bytes(content, "image")

@app.post("/parse_ocr_upload")
async def parse_ocr_upload(file: UploadFile = File(...)):
    content = await file.read()
    return _ocr_bytes(content, file.filename or "unknown")

def _ocr_bytes(content: bytes, filename: str) -> OCRResult:
    img = Image.open(io.BytesIO(content))
    try:
        from paddleocr import PaddleOCR
        import numpy as np, cv2
        ocr = PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)
        nparr = np.frombuffer(content, np.uint8)
        cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        results = ocr.ocr(cv_img)
        lines = []
        if results and results[0]:
            for line in results[0]:
                lines.append(line[1][0])
        return OCRResult(file_name=filename, full_text="\n".join(lines), image_size=[cv_img.shape[1], cv_img.shape[0]])
    except (ImportError, Exception):
        return OCRResult(
            status="partial", file_name=filename,
            full_text=f"[OCR未安装] 图片尺寸:{img.size[0]}x{img.size[1]}，安装: pip install paddlepaddle paddleocr",
            image_size=list(img.size),
        )


@app.get("/health")
async def health():
    return {"status": "ok", "services": ["parse_pdf", "parse_word", "parse_ocr"]}


if __name__ == "__main__":
    import uvicorn, os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

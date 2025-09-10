import os
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# ระบุ path ของ Tesseract OCR
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# -------------------------
# STEP 1: OCR PDF to Text
# -------------------------
def pdf_to_text_with_ocr(pdf_path, lang='tha'):
    doc = fitz.open(pdf_path)
    full_text = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap()
        img = Image.open(io.BytesIO(pix.tobytes()))

        text = pytesseract.image_to_string(img, lang=lang)
        full_text.append(f"Page {page_num + 1}:\n{text}")
        print(f"✅ OCR Processed page {page_num + 1}/{len(doc)}")

    return full_text  # list of page texts

# -------------------------
# STEP 2: Convert to LangChain Documents
# -------------------------
def make_langchain_documents(page_texts):
    return [Document(page_content=page_text, metadata={"page": i + 1}) for i, page_text in enumerate(page_texts)]

# -------------------------
# STEP 3: Split, Embed, Build ChromaDB
# -------------------------
def build_chroma_db_from_documents(documents, model_name="paraphrase-multilingual-MiniLM-L12-v2", persist_dir="./chroma_db"):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(documents)

    embedding = SentenceTransformerEmbeddings(model_name=model_name)
    chroma_store = Chroma.from_documents(docs, embedding, persist_directory=persist_dir)
    chroma_store.persist()

    print("✅ ChromaDB index saved.")
    print(f"📄 Loaded {len(documents)} documents (pages)")
    print(f"🔖 Split into {len(docs)} chunks")
    print(f"📝 Sample chunk:\n{docs[5].page_content[:500]}")

# -------------------------
# MAIN EXECUTION
# -------------------------
if __name__ == "__main__":
    PDF_PATH = os.environ.get("RAG_PDF_PATH", "goldfish_guide.pdf")
    EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "intfloat/multilingual-e5-large")

    ocr_pages = pdf_to_text_with_ocr(PDF_PATH, lang="tha")
    langchain_docs = make_langchain_documents(ocr_pages)
    build_chroma_db_from_documents(langchain_docs, model_name=EMBED_MODEL_NAME, persist_dir="./chroma_db")


print("ไม้เอก ไม้โท ไม้ตรี ไม้จัตวา")

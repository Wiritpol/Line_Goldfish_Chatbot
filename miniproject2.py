import os
import time
from flask import Flask, request, abort
from linebot import LineBotApi, WebhookHandler
from linebot.exceptions import InvalidSignatureError
from linebot.models import MessageEvent, TextMessage, TextSendMessage

from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama

# -------------------------
# Configuration
# -------------------------
PDF_PATH = os.environ.get("RAG_PDF_PATH", "goldfish_guide.pdf")
CHROMA_DIR = os.environ.get("CHROMA_DIR", "./chroma_db")
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "intfloat/multilingual-e5-large")
RETRIEVAL_K = int(os.environ.get("RETRIEVAL_K", "7"))

CHANNEL_SECRET = os.environ.get("LINE_CHANNEL_SECRET", "XXX")
CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "XXX")

# -------------------------
# Global Chat History
# -------------------------
chat_history = []  # Store the history of the conversation

# -------------------------
# Helper Functions
# -------------------------
def build_chat_llm():
    model_name = os.environ.get("OLLAMA_MODEL", "gemma3:4b")
    chat_llm = ChatOllama(model=model_name)
    print(f"[LLM] Using Ollama model: {model_name}")
    return chat_llm

def build_prompt(context: str, user_input: str) -> str:
    return f"""
คุณคือผู้เชี่ยวชาญด้านการเลี้ยงปลาทองในประเทศไทย
ข้อมูลต่อไปนี้เป็นคู่มือจากเอกสารจริงที่ใช้ตอบคำถามของผู้ใช้

[ข้อมูลจากเอกสาร]
{context}

[คำถามจากผู้ใช้]
{user_input}

[คำตอบที่ถูกต้อง ชัดเจน กระชับ และไม่เกินขอบเขตข้อมูล]
""".strip()

# -------------------------
# Flask + LINE Bot
# -------------------------
app = Flask(__name__)
line_bot_api = LineBotApi(CHANNEL_ACCESS_TOKEN)
handler = WebhookHandler(CHANNEL_SECRET)

@app.route("/", methods=["POST"])
def callback():
    signature = request.headers.get("X-Line-Signature", "")
    body = request.get_data(as_text=True)
    try:
        handler.handle(body, signature)
    except InvalidSignatureError:
        abort(400)
    return "OK"

@handler.add(MessageEvent, message=TextMessage)
def handle_message(event: MessageEvent):
    query = event.message.text

    # Retrieve docs with similarity scores
    results = app.config["VECTORSTORE"].similarity_search_with_score(query, k=RETRIEVAL_K)
    
    # Filter by threshold
    filtered_docs = [doc for doc, score in results if score >= 0.6]
    
    if not filtered_docs:
        context = "[No document found above similarity threshold 0.8]"
    else:
        context = "\n\n".join(d.page_content for d in filtered_docs)
    
    # Keep history of chat for context
    global chat_history
    chat_history.append(f"User: {query}")

    # Build prompt with context and history
    history_context = "\n".join(chat_history[-5:])  # Keep last 5 interactions for context
    prompt = build_prompt(f"{context}\n\n{history_context}", query)

    # Call LLM
    response = app.config["CHAT_LLM"].invoke(prompt)
    answer = getattr(response, "content", str(response)) or "[ERROR] Empty response"

    # Save to history
    chat_history.append(f"Bot: {answer}")

    # Reply
    # Truncate for LINE reply
    if len(answer) > 1900:
        answer = answer[:1900] + "\n… (truncated)"
    
    line_bot_api.reply_message(event.reply_token, TextSendMessage(text=answer))

# -------------------------
# Main Entry
# -------------------------
if __name__ == "__main__":
    print("[BOOT] Loading Chroma index…")
    embedding = SentenceTransformerEmbeddings(model_name=EMBED_MODEL_NAME)
    
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embedding
    )

    print("[BOOT] Initializing chat LLM…")
    chat_llm = build_chat_llm()

    app.config["VECTORSTORE"] = vectorstore
    app.config["CHAT_LLM"] = chat_llm

    port = int(os.environ.get("PORT", "5000"))
    print(f"[RUN] Flask listening on 0.0.0.0:{port}")
    app.run(port=port)

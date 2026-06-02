
import logging
import os
import time
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, MessageHandler, filters
import google.generativeai as genai
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 1. SETUP LOGGING ---
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

# --- 2. KONFIGURASI ---
TELEGRAM_TOKEN = "YOUR_KEY_TOKEN"
GOOGLE_API_KEY = "YOUR_KEY_TOKEN"
DB_PATH = "chroma_db_storage"
UPLOAD_DIR = "core_dataset"

if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

genai.configure(api_key=GOOGLE_API_KEY)
model_gemini = genai.GenerativeModel('gemini-flash-latest')
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# --- 3. HANDLE UPLOAD PDF ---
async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    file = await update.message.document.get_file()
    file_name = update.message.document.file_name
    
    if not file_name.lower().endswith('.pdf'):
        await update.message.reply_text("Maaf bro, kirim file PDF ya biar saya bisa belajar.")
        return

    status_msg = await update.message.reply_text(f"⏳ Sedang memasukkan '{file_name}' ke database...")
    
    try:
        file_path = os.path.join(UPLOAD_DIR, file_name)
        await file.download_to_drive(file_path)

        loader = PyPDFLoader(file_path)
        pages = loader.load()
        
        # Perkecil chunk_size agar data angka/tabel tidak terpotong jauh
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(pages)

        # Force Persist
        vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
        vectorstore.add_documents(chunks)
        vectorstore.persist()
        
        await status_msg.edit_text(f"✅ Sip! Data '{file_name}' sudah masuk ke memori saya. Coba tanya sekarang!")

    except Exception as e:
        logger.error(f"Error indexing: {str(e)}")
        await status_msg.edit_text("Gagal baca PDF-nya, bro.")

# --- 4. HANDLE PHOTO ---
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Fotonya oke, tapi saya belum bisa baca gambar. Kirim PDF-nya aja ya!")

# --- 5. LOGIKA TANYA JAWAB (RAG) ---
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    start_time = time.time()
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    try:
        # Load ulang database secara total setiap ada pertanyaan
        vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
        
        # Cari 5 dokumen (sebelumnya cuma 3) agar lebih akurat
        docs = vectorstore.similarity_search(user_text, k=5)
        
        context_parts = [d.page_content for d in docs]
        sources = list(set([f"{os.path.basename(d.metadata.get('source', 'Unknown'))} (Hal. {d.metadata.get('page', 0) + 1})" for d in docs]))
        
        full_context = "\n\n".join(context_parts)
        
        full_prompt = f"""Anda adalah asisten Corporate Brain. 
        Tugas Anda menjawab pertanyaan berdasarkan KONTEKS yang diberikan.
        Jika di konteks ada angka atau biaya, sebutkan secara detail.
        
        KONTEKS:
        {full_context}
        
        PERTANYAAN:
        {user_text}"""
        
        response = model_gemini.generate_content(full_prompt)
        latency = time.time() - start_time
        answer = response.text
        
        # Logika deteksi jawaban gagal
        fail_phrases = ["maaf", "tidak menemukan", "tidak tahu", "tidak ada dalam konteks"]
        is_fail = any(phrase in answer.lower() for phrase in fail_phrases)

        latency_info = f"\n\n---\n⏱️ *Latency: {latency:.2f} detik*"

        if not is_fail:
            source_text = "\n\n📚 **Sumber:**\n" + "\n".join([f"- {s}" for s in sources])
            await update.message.reply_text(f"{answer}{latency_info}{source_text}", parse_mode='Markdown')
        else:
            await update.message.reply_text(f"{answer}{latency_info}", parse_mode='Markdown')
            
    except Exception as e:
        logger.error(f"Error chat: {str(e)}")
        await update.message.reply_text("Ada kendala teknis, bro.")

if __name__ == '__main__':
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.Document.PDF, handle_document))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))
    print("🚀 BOT READY!")
    app.run_polling()
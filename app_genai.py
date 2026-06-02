

import streamlit as st
import os
import time
import google.generativeai as genai
from langchain_community.document_loaders import PyMuPDFLoader 
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- 1. KONFIGURASI ---
FOLDER_PATH = "core_dataset"
DB_PATH = "chroma_db_storage"
GOOGLE_API_KEY = "YOUR_KEY"

genai.configure(api_key=GOOGLE_API_KEY)
# Menggunakan model yang sudah terbukti jalan di akun kamu
model_gemini = genai.GenerativeModel('gemini-flash-latest') 

st.set_page_config(page_title="AI Assistant Corporate Brain v2026", layout="wide")

st.markdown("""
    <style>
    [data-testid="stChatMessageAvatarUser"] { background-color: #28a745 !important; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. LOGIKA DATABASE ---
@st.cache_resource
def init_db():
    if not os.path.exists(FOLDER_PATH) or not os.listdir(FOLDER_PATH):
        return None
    
    all_docs = []
    files = [f for f in os.listdir(FOLDER_PATH) if f.endswith(".pdf")]
    for file in files:
        loader = PyMuPDFLoader(os.path.join(FOLDER_PATH, file))
        all_docs.extend(loader.load())

    if not all_docs: return None

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(all_docs)
    
    # Embedding lokal (HuggingFace) - Stabil & Gratis
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    return Chroma.from_documents(
        documents=splits, 
        embedding=embeddings, 
        persist_directory=DB_PATH
    )

# --- 3. SIDEBAR ---
with st.sidebar:
    st.header("📂 DATA CENTER")
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploaded_file = st.file_uploader("Upload PDF", type="pdf", key=f"up_{st.session_state.uploader_key}")
    
    if uploaded_file and st.button("Proses Dokumen"):
        if not os.path.exists(FOLDER_PATH): os.makedirs(FOLDER_PATH)
        with open(os.path.join(FOLDER_PATH, uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.cache_resource.clear()
        st.session_state.uploader_key += 1
        st.success("Berhasil diindeks!")
        time.sleep(1)
        st.rerun()

    st.write("---")
    st.subheader("FILE TERSEDIA:")
    if os.path.exists(FOLDER_PATH):
        for f in os.listdir(FOLDER_PATH):
            st.markdown(f"📄 `{f}`")
    
    if st.button("🗑️ Reset All"):
        import shutil
        if os.path.exists(DB_PATH): shutil.rmtree(DB_PATH)
        if os.path.exists(FOLDER_PATH): shutil.rmtree(FOLDER_PATH)
        st.cache_resource.clear()
        st.session_state.messages = []
        st.rerun()

# --- 4. INTERFACE CHAT ---
st.title("🤖 AI ASSISTANT CORPORATE BRAIN")
st.caption("Engine: Gemini Flash Latest | Mode: Hybrid RAG ")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Tanyakan isi dokumen..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    vectorstore = init_db()
    
    with st.chat_message("assistant"):
        if vectorstore is None:
            st.warning("Data Center kosong. Silakan upload PDF di sidebar.")
        else:
            with st.spinner("Menganalisis dokumen..."):
                start_time = time.time() # Mulai hitung latency
                
                # 1. Retrieval (Cari dokumen relevan)
                docs = vectorstore.similarity_search(prompt, k=5)
                
                # 2. Ekstrak Konteks & Sumber
                context_parts = []
                sources = []
                for doc in docs:
                    context_parts.append(doc.page_content)
                    # Ambil nama file dan nomor halaman dari metadata
                    source_name = os.path.basename(doc.metadata.get('source', 'Unknown'))
                    page_num = doc.metadata.get('page', 0) + 1
                    source_info = f"{source_name} (Hal. {page_num})"
                    if source_info not in sources:
                        sources.append(source_info)
                
                context = "\n\n".join(context_parts)
                
                # 3. Prompt Engineering
                full_prompt = f"""Anda adalah asisten profesional Corporate Brain.
                Gunakan HANYA informasi dari Konteks di bawah untuk menjawab.

                ATURAN:
                1. Jika tidak ada di Konteks, jawab: "Maaf, saya tidak menemukan informasi tersebut di dokumen."
                2. Jawab dengan singkat, padat, dan profesional.
                3. Jika Konteks tidak relevan, jangan mengarang kata-kata.
                
                KONTEKS:
                {context}
                
                PERTANYAAN:
                {prompt}
                
                Jawaban:"""
                
                try:
                    # 4. Generate Response
                    response = model_gemini.generate_content(full_prompt)
                    latency = time.time() - start_time # Hitung selisih waktu
                    
                    final_answer = response.text
                    
                    # Tambahkan footer Latency dan Sumber jika jawaban ditemukan
                    if "Maaf, saya tidak menemukan informasi" not in final_answer:
                        source_text = "\n\n**Sumber Dokumen:**\n" + "\n".join([f"- {s}" for s in sources])
                        full_display = f"{final_answer}\n\n---\n⏱️ *Latency: {latency:.2f} detik*{source_text}"
                    else:
                        full_display = f"{final_answer}\n\n---\n⏱️ *Latency: {latency:.2f} detik*"
                    
                    st.markdown(full_display)
                    st.session_state.messages.append({"role": "assistant", "content": full_display})
                    
                except Exception as e:
                    st.error(f"Gagal memanggil Gemini: {str(e)}")


# INI MENGGUNAKAN PyMuPDFLoader

import streamlit as st
import os
import time
# UPGRADE: Menggunakan PyMuPDF untuk pembacaan PDF yang lebih akurat
from langchain_community.document_loaders import PyMuPDFLoader 
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- 1. CONFIG ---
FOLDER_PATH = "core_dataset"
DB_PATH = "chroma_db_storage"
LLM_MODEL = "phi3"
EMBED_MODEL = "nomic-embed-text"

st.set_page_config(page_title="AI Assistant Corporate Brain", layout="wide")

# CSS untuk Warna Icon User HIJAU
st.markdown("""
    <style>
    [data-testid="stChatMessageAvatarUser"] { background-color: #28a745 !important; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. FUNGSI SIMPAN FILE UPLOAD ---
def save_uploaded_file(uploaded_file):
    if not os.path.exists(FOLDER_PATH):
        os.makedirs(FOLDER_PATH)
    file_path = os.path.join(FOLDER_PATH, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return True

# --- 3. LOGIKA DATABASE ---
@st.cache_resource
def init_db():
    if not os.path.exists(FOLDER_PATH) or not os.listdir(FOLDER_PATH):
        return None
    
    all_docs = []
    for file in os.listdir(FOLDER_PATH):
        if file.endswith(".pdf"):
            # UPGRADE: Menggunakan PyMuPDFLoader untuk menangani layout kompleks
            loader = PyMuPDFLoader(os.path.join(FOLDER_PATH, file))
            all_docs.extend(loader.load())

    if not all_docs: return None

    # Penyesuaian chunk agar narasi SOP tidak terputus di tengah kalimat penting
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "]
    )
    splits = text_splitter.split_documents(all_docs)
    
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma.from_documents(
        documents=splits, 
        embedding=embeddings, 
        persist_directory=DB_PATH
    )

# --- 4. SIDEBAR ---
with st.sidebar:
    st.header("📂 DATA CENTER")
    
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploaded_file = st.file_uploader("Upload Dokumen PDF Baru", type="pdf", key=f"up_{st.session_state.uploader_key}")
    
    if uploaded_file is not None:
        if st.button("Proses Dokumen Baru"):
            with st.spinner("Mengunggah dan memproses..."):
                save_uploaded_file(uploaded_file)
                # Bersihkan cache agar database di-reload
                st.cache_resource.clear()
                st.session_state.uploader_key += 1
                st.success("Dokumen berhasil diproses!")
                time.sleep(1)
                st.rerun()

    st.write("---")
    st.subheader("FILE TERSEDIA:")
    if os.path.exists(FOLDER_PATH):
        files = [f for f in os.listdir(FOLDER_PATH) if f.endswith(".pdf")]
        for f in files:
            st.markdown(f"📄 `{f}`")
    
    if st.button("🗑️ Reset Chat & DB"):
        st.cache_resource.clear()
        # Menghapus metadata database secara fisik jika diperlukan manual
        # Shutil.rmtree(DB_PATH) bisa ditambahkan di sini jika ingin benar-benar wipe
        st.session_state.messages = []
        st.session_state.uploader_key += 1
        st.rerun()

# --- 5. INTERFACE CHAT ---
st.title("🤖 AI ASSISTANT CORPORATE BRAIN")
st.caption(f"Engine: Ollama ({LLM_MODEL}) | Database: ChromaDB | Reader: PyMuPDF | Optimizer: Active")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Tanyakan sesuatu tentang dokumen..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    vectorstore = init_db()
    
    with st.chat_message("assistant"):
        if vectorstore is None:
            st.warning("Data Center kosong. Silakan upload PDF di sidebar.")
        else:
            with st.spinner("Mencari jawaban..."):
                start_time = time.time()
                
                # 1. Retrieval
                retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                docs = retriever.invoke(prompt)
                
                # 2. Susun Konteks & Metadata
                context = ""
                sources = []
                for i, doc in enumerate(docs):
                    context += f"\n--- Dokumen {i+1} ---\n{doc.page_content}\n"
                    source_info = f"{os.path.basename(doc.metadata.get('source', 'Unknown'))} (Hal. {int(doc.metadata.get('page', 0)) + 1})"
                    if source_info not in sources:
                        sources.append(source_info)
                
                # 3. Prompt Template (Lebih Ketat)
                template = """Anda adalah asisten profesional, Tugas Anda adalah menjadi asisten Corporate Brain yang JUJUR.
                Gunakan HANYA informasi dari Konteks di bawah untuk menjawab.

                ATURAN MUTLAK:
                1. Jika pertanyaan tidak terjawab di Konteks, Jawab HANYA: "Maaf, saya tidak menemukan informasi tersebut di dokumen."(tidak perlu jawab aneh-aneh)
                2. JANGAN tambahkan penjelasan lain di luar Konteks.
                3. JANGAN mengarang informasi denga kata-kata aneh.
                4. Jika Konteks tidak relevan, jangan gunakan.
                5. Jawab dengan singkat dan padat.

                Konteks: {context}
                
                Pertanyaan: {question}
                Jawaban:"""
                
                qa_prompt = PromptTemplate.from_template(template)
                chain = ({"context": lambda x: context, "question": RunnablePassthrough()} 
                         | qa_prompt | OllamaLLM(model=LLM_MODEL) | StrOutputParser())
                
                response = chain.invoke(prompt)
                latency = time.time() - start_time
                
                # 4. Logika Filter Sumber: Jangan tampilkan sumber jika jawaban ditolak
                if "Maaf, saya tidak menemukan informasi" in response:
                    full_res = f"{response}\n\n---\n⏱️ *Latency: {latency:.2f} detik*"
                else:
                    source_text = "\n\n**Sumber Dokumen:**\n" + "\n".join([f"- {s}" for s in sources])
                    full_res = f"{response}\n\n---\n⏱️ *Latency: {latency:.2f} detik*{source_text}"
                
                st.markdown(full_res)
                st.session_state.messages.append({"role": "assistant", "content": full_res})
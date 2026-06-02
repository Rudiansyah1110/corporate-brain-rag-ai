# Corporate Brain AI Assistant (RAG System)

An end-to-end Corporate Brain AI Assistant built with Retrieval-Augmented Generation (RAG) architecture. This system allows users to upload enterprise PDF documents (such as SOPs, regulations, or manuals) and query them through both an interactive Web Dashboard and a secure Telegram Bot interface, completely eliminating model hallucinations by grounding answers strictly on provided business data.

---

## 🛠️ Key Features

- **Multi-Platform UI:** Supports interaction via a lightweight Streamlit Web Dashboard and a responsive Python-Telegram-Bot.
- **High-Accuracy Extraction:** Utilizes PyMuPDF (Fitz) for advanced text and document layout extraction.
- **Strict Guardrails:** Configured with robust prompt engineering rules to ensure honest, factual answers and mitigate AI hallucinations.
- **Hybrid LLM Capabilities:** Tested with local LLMs (Ollama Phi3) and fully optimized with Cloud Infrastructure integration (Google GenAI Gemini API) to resolve latency bottlenecks.
- **Persistent Vector Storage:** Embedded data points are indexed and stored locally using ChromaDB for semantic search capabilities.

---

## Tech Stack

- **Core Framework:** LangChain (Python)
- **Document Reader:** PyMuPDF (PyMuPDFLoader)
- **Vector Database:** ChromaDB
- **LLMs & Embeddings:** Google GenAI (Gemini API), Ollama (Phi3), Nomic-Embed-Text
- **User Interface:** Streamlit & Python-Telegram-Bot API

---
## Installation & Local Setup
1. Install Dependencies
Ensure you have Python installed, then run:
- pip install streamlit langchain langchain-community langchain-ollama langchain-core pymupdf chromadb python-telegram-bot

2. Environment Configuration
Make sure to configure your API keys inside the respective application scripts before executing:
- Replace YOUR_TELEGRAM_BOT_TOKEN_HERE with your actual Telegram Token.
- Replace YOUR_GOOGLE_GEMINI_API_KEY_HERE with your Gemini API Key.

3. Running the Applications
```text
-- To launch the Web Dashboard:
# streamlit run app_genai.py

-- To launch the Telegram Bot:
# python bot_ai_assist_tele.py
```

---
## Project Structure

```text
├── app_genai.py          # Streamlit UI powered by Google Gemini API
├── app_phi3_pymupdf.py   # Streamlit UI powered by local Ollama (Phi3)
├── bot_ai_assist_tele.py # Telegram Bot integration script
├── .gitignore            # Ignored database storage and raw PDF assets
└── README.md             # Project documentation


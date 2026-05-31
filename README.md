# AI-Powered-Pharmaceutical-Terminology-Chatbot-
This project develops an AI-powered chatbot using LangChain and RAG to answer pharmaceutical terminology queries accurately. It retrieves relevant information from a Pharmacy Dictionary PDF and generates context-aware responses using a language model, with an interactive GUI for easy user access.
# ---------- WINDOWS FIX (MUST BE FIRST) ----------
import sys, types
sys.modules["pwd"] = types.ModuleType("pwd")

# ---------- IMPORTS ----------
import os
import gradio as gr

from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ---------- CONFIG ----------
PDF_PATH = r"C:\Users\Admin\Desktop\pharma\Pharmacy Dictionary.pdf"
INDEX_PATH = r"C:\Users\Admin\Desktop\pharma\faiss_pharmacy_index"
MODEL_ID = "google/flan-t5-base"

# ---------- LOAD & PREPARE DATA ----------
print("Loading PDF...")
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = splitter.split_documents(documents)

print("Loading embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if os.path.exists(INDEX_PATH):
    print("Loading FAISS index...")
    vectorstore = FAISS.load_local(INDEX_PATH, embeddings)
else:
    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(INDEX_PATH)

# ---------- LOAD LLM ----------
MODEL_ID = "google/flan-t5-small"

print("Loading FLAN-T5 (small) model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)

generator = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=256
)

print("System ready ✅")


# ---------- CHAT FUNCTION ----------
def pharma_chat(user_message, history):
    retrieved_docs = vectorstore.similarity_search(user_message, k=3)
    context = "\n".join(doc.page_content for doc in retrieved_docs)

    prompt = (
        "You are a pharmaceutical terminology assistant.\n"
        "Answer using only the context below.\n"
        "If not found, say \"Not found in the document\".\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{user_message}\n\n"
        "Answer:"
    )

    response = generator(prompt)[0]["generated_text"]
    return response

# ---------- GRADIO UI ----------
demo = gr.ChatInterface(
    fn=pharma_chat,
    title="💊 Pharmacy Dictionary Chatbot",
    description="Ask pharmaceutical terminology questions based on the Pharmacy Dictionary PDF.",
    examples=[
        "What is bioavailability?",
        "Define enteric coating",
        "What is first-pass metabolism?",
        "what is pharmacokinetic"
    ]
)

demo.launch()

import streamlit as st
import tempfile
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ── Page Config ────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)

# ── Session State ──────────────────────────────────────────────
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": "user"/"assistant", "content": "..."}

# ── Prompt ─────────────────────────────────────────────────────
prompt_template = PromptTemplate.from_template("""
You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question:
{question}

Answer:
""")

# ══════════════════════════════════════════════════════════════
# SIDEBAR — Upload
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("📄 PDF RAG Chatbot")
    st.markdown("---")
    st.subheader("Upload Document")

    upload = st.file_uploader("Choose a PDF file", type="pdf")

    if upload and st.session_state.vectorstore is None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(upload.read())
            tmp.flush()
            pdf_name = tmp.name

        try:
            with st.spinner("Processing PDF..."):
                loader = PyMuPDFLoader(pdf_name)
                docs = loader.load()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=100,
                    separators=["\n\n", "\n", ".", " ", ""]
                )
                chunks = splitter.split_documents(docs)

                embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    openai_api_key=OPENAI_API_KEY,
                    chunk_size=2000
                )

                vs = FAISS.from_documents(chunks, embeddings)
                st.session_state.vectorstore = vs

            st.success(f"✅ Ready! ({len(docs)} pages, {len(chunks)} chunks)")

        finally:
            os.unlink(pdf_name)

    elif st.session_state.vectorstore:
        st.success("✅ PDF already loaded!")
        if st.button("🗑️ Clear & Upload New PDF"):
            st.session_state.vectorstore = None
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")

    # Chat history in sidebar
    if st.session_state.chat_history:
        st.subheader("🕘 Chat History")
        for i, msg in enumerate(st.session_state.chat_history):
            if msg["role"] == "user":
                st.markdown(f"**You:** {msg['content'][:60]}{'...' if len(msg['content']) > 60 else ''}")

# ══════════════════════════════════════════════════════════════
# MAIN — Chat
# ══════════════════════════════════════════════════════════════
st.title("💬 Chat with your PDF")

if not st.session_state.vectorstore:
    st.info("👈 Upload a PDF from the sidebar to get started.")
else:
    # Display full chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Chat input
    question = st.chat_input("Ask something about your document...")

    if question:
        # Show user message immediately
        with st.chat_message("user"):
            st.write(question)
        st.session_state.chat_history.append({"role": "user", "content": question})

        # Retrieve + Generate
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                retriever = st.session_state.vectorstore.as_retriever(
                    search_kwargs={"k": 5}
                )
                results = retriever.invoke(question)
                context = "\n\n".join([r.page_content for r in results])

                final_prompt = prompt_template.format(
                    context=context,
                    question=question
                )

                llm = ChatOpenAI(
                    model="gpt-4o-mini",
                    openai_api_key=OPENAI_API_KEY,
                    temperature=0
                )
                response = llm.invoke(final_prompt)
                answer = response.content

            st.write(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
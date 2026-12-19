# Importing libraries
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from google import genai
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Streamlit page (this must be the first Streamlit command)
st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📄",
    layout="wide",
)

# Settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 3
MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Load API key
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("GEMINI_API_KEY not found. Add it to a .env file (see README).")
    st.stop()

client = genai.Client(api_key=API_KEY)

st.title("📄 Intelligent Document Assistant")

st.markdown("""
Upload any PDF document and ask questions about it using
**Google Gemini + FAISS + RAG**.
""")


# Load the embedding model only once
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


# Process PDF
def process_pdf(uploaded_file):

    # Save PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
        temp.write(uploaded_file.getbuffer())
        pdf_path = temp.name

    # Load PDF, then delete the temporary file
    try:
        documents = PyPDFLoader(pdf_path).load()
    finally:
        os.remove(pdf_path)

    # Split document
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    # Scanned PDFs have no text to search
    if not any(chunk.page_content.strip() for chunk in chunks):
        return None

    # Create FAISS vector database
    return FAISS.from_documents(chunks, load_embeddings())


# Prompt
def create_prompt(context, question):

    return f"""
You are an Intelligent Document Assistant.

Answer ONLY using the given context.

If the answer is unavailable, say:

"I could not find the answer in the uploaded document."

Context:

{context}

Question:

{question}

Answer:
"""


# Question Answering
def ask_question(question, vector_db):

    retrieved_docs = vector_db.similarity_search(query=question, k=TOP_K)

    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    prompt = create_prompt(context, question)

    response = client.models.generate_content(
        model=MODEL_NAME, contents=prompt
    )

    pages = []

    for doc in retrieved_docs:

        page = doc.metadata.get("page", 0) + 1

        if page not in pages:
            pages.append(page)

    return {
        "answer": response.text,
        "pages": pages,
    }


# Session State
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

# Sidebar
with st.sidebar:

    st.header("📂 Upload PDF")

    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file:
        st.success(uploaded_file.name)

    process_button = st.button("📥 Process Document")

# Process Button
if process_button:

    if uploaded_file is None:

        st.warning("Please upload a PDF.")

    else:

        with st.spinner("Processing..."):
            vector_db = process_pdf(uploaded_file)

        if vector_db is None:
            st.error("No text found. Scanned PDFs are not supported.")
        else:
            st.session_state.vector_db = vector_db
            st.success("✅ PDF processed successfully.")

# Ask Question
st.header("💬 Ask a Question")

question = st.text_input("Enter your question")

if st.button("🚀 Generate Answer"):

    if st.session_state.vector_db is None:

        st.warning("Please process a PDF first.")

    elif question.strip() == "":

        st.warning("Please enter a question.")

    else:

        try:
            with st.spinner("Generating Answer..."):
                result = ask_question(question, st.session_state.vector_db)

            st.subheader("🤖 Answer")

            st.write(result["answer"])

            with st.expander("📚 Source Pages"):

                for page in result["pages"]:
                    st.write(f"📄 Page {page}")

        except Exception as error:
            st.error(f"Could not generate an answer: {error}")

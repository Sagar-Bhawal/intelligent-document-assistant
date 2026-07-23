# Importing libraries
import os
import tempfile
from dotenv import load_dotenv
import streamlit as st
from google import genai
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load API Key
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("❌ GEMINI_API_KEY not found.")
    st.stop()

client = genai.Client(api_key=API_KEY)

# Streamlit Page
st.set_page_config(page_title="Intelligent Document Assistant", page_icon="📄", layout="wide")

st.title("📄 Intelligent Document Assistant")

st.markdown("""
Upload any PDF document and ask questions about it using
**Google Gemini + FAISS + RAG**.
""")

# Process PDF
def process_pdf(uploaded_file):

    # Save PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:

        temp.write(uploaded_file.getbuffer())

        pdf_path = temp.name

    # Load PDF
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    # Split document
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    chunks = splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Create FAISS
    vector_db = FAISS.from_documents(chunks, embeddings)

    return vector_db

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

    retrieved_docs = vector_db.similarity_search(query=question, k=3)

    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    prompt = create_prompt(context, question)

    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)

    pages = []

    for doc in retrieved_docs:

        page = doc.metadata.get("page", 0) + 1

        if page not in pages:
            pages.append(page)

    return {
        "answer": response.text,
        "pages": pages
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

            st.session_state.vector_db = process_pdf(uploaded_file)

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

        with st.spinner("Generating Answer..."):

            result = ask_question(question, st.session_state.vector_db)

        st.subheader("🤖 Answer")

        st.write(result["answer"])

        with st.expander("📚 Source Pages"):

            for page in result["pages"]:
                st.write(f"📄 Page {page}")
        
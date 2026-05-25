import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_chroma import Chroma

load_dotenv()

st.title("📄 RAG Chatbot — Chat with your PDF")

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(
        model="gemma-4-31b-it",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

embeddings = load_embeddings()
llm = load_llm()

def extract_text(response):
    if isinstance(response.content, list):
        for block in response.content:
            if block.get("type") == "text":
                return block['text']
    return response.content

def rephrase_question(question, chat_history):
    if not chat_history:
        return question
    
    history_text = "\n".join([
        f"Human: {m.content}" if isinstance(m, HumanMessage) else f"Assistant: {m.content}"
        for m in chat_history
    ])
    
    rephrase_prompt = f"""
Given this conversation history:
{history_text}

Rephrase this follow-up question as a standalone question:
{question}

Return ONLY the rephrased question, nothing else.
"""
    response = llm.invoke(rephrase_prompt)
    return extract_text(response).strip()

def rag_answer(question, vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    
    answer_prompt = f"""
Answer the question based only on the following context:

{context}

Question: {question}

If the answer is not in the context, say "I don't have enough information to answer this question."
"""
    response = llm.invoke(answer_prompt)
    return extract_text(response)

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file and uploaded_file.name != st.session_state.processed_file:
    with st.spinner("Processing PDF..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )
        chunks = splitter.split_documents(pages)

        st.session_state.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        st.session_state.processed_file = uploaded_file.name
        st.session_state.chat_history = []
        st.success(f"✅ PDF processed — {len(pages)} pages, {len(chunks)} chunks")

if st.session_state.vectorstore:
    for msg in st.session_state.chat_history:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.write(msg.content)
        else:
            with st.chat_message("assistant"):
                st.write(msg.content)

    user_question = st.chat_input("Ask a question about your PDF...")

    if user_question:
        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                standalone_question = rephrase_question(
                    user_question,
                    st.session_state.chat_history
                )
                response = rag_answer(standalone_question, st.session_state.vectorstore)
                st.write(response)

        st.session_state.chat_history.append(HumanMessage(content=user_question))
        st.session_state.chat_history.append(AIMessage(content=response))

else:
    st.info("👆 Please upload a PDF to start chatting.")
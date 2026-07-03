from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain_groq import ChatGroq
import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Career Assistant Chatbot", page_icon="🤖", layout="centered")

st.markdown("""
    <style>
        .title {
            font-size: 36px !important;
            font-weight: bold;
            color: white;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            font-size: 18px !important;
            color: #f1f1f1;
            text-align: center;
            margin-bottom: 30px;
        }
        .source {
            font-size: 12px;
            color: #999;
            margin-top: -8px;
        }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading resume and building knowledge base...")
def load_chain():
    loader = PyPDFLoader('Hritik_Shelar_Resume.pdf')
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.1-8b-instant"
    )

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        return_source_documents=True
    )

qa_chain = load_chain()
st.sidebar.image("https://avatars.githubusercontent.com/u/9919?s=200&v=4", width=100)
st.sidebar.title("💼 About Hritik")
st.sidebar.markdown("""
**📍 Location:** Stuttgart, Germany  
**📧 Email:** [hritikshelar391@gmail.com](mailto:hritikshelar391@gmail.com)  
**🌐 GitHub:** [github.com/Hriitiik](https://github.com/Hriitiik)  
""")

if st.sidebar.button("🗑️ Clear chat"):
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.rerun()

st.markdown("<div class='title'>🤖 Career Assistant Chatbot</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Ask me anything about Hritik's experience, skills, and projects!</div>", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            for src in msg["sources"]:
                st.markdown(f"<div class='source'>📄 Source: {src}</div>", unsafe_allow_html=True)

query = st.chat_input("💬 Ask a question about Hritik...")

if query:
    with st.chat_message("user"):
        st.markdown(query)
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = qa_chain.invoke({
                "question": query,
                "chat_history": st.session_state.chat_history
            })
            answer = result["answer"]
            sources = [
                doc.metadata.get("source", "Resume")
                for doc in result.get("source_documents", [])
            ]
            st.markdown(answer)
            for src in sources:
                st.markdown(f"<div class='source'>📄 Source: {src}</div>", unsafe_allow_html=True)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
    st.session_state.chat_history.append((query, answer))
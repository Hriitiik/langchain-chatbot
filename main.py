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

#load resume
loader = PyPDFLoader('MyResume.pdf')
docs = loader.load()

#split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(docs)

#embed and store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)

#setup chat model
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant"
)
qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)

#ui streamlit
st.markdown("""
    <style>
        body {
            background: linear-gradient(135deg, #1f1c2c, #928DAB);
            font-family: 'Segoe UI', sans-serif;
        }
        .title {
            font-size: 36px !important;
            font-weight: bold;
            color: white;
            text-align: center;
            margin-bottom: 20px;
        }
        .subtitle {
            font-size: 18px !important;
            color: #f1f1f1;
            text-align: center;
            margin-bottom: 40px;
        }
        .chat-bubble-user {
            background-color: #0078FF;
            color: white;
            padding: 10px 15px;
            border-radius: 15px;
            margin: 5px 0;
            max-width: 70%;
            margin-left: auto;
        }
        .chat-bubble-bot {
            background-color: #f1f1f1;
            color: black;
            padding: 10px 15px;
            border-radius: 15px;
            margin: 5px 0;
            max-width: 70%;
            margin-right: auto;
        }
        .source {
            font-size: 12px;
            color: #ccc;
        }
    </style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://avatars.githubusercontent.com/u/9919?s=200&v=4", width=100)  # replace with your photo if you like
st.sidebar.title("💼 About Hritik")
st.sidebar.markdown("""
**📍 Location:** Stuttgart, Germany  
**📧 Email:** [hritikshelar391@gmail.com](mailto:hritikshelar391@gmail.com)  
**🌐 GitHub:** [github.com/Hriitiik](https://github.com/Hriitiik)  
""")

st.markdown("<div class='title'>🤖 Career Assistant Chatbot</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Ask me anything about Hritik's experience, skills, and projects!</div>", unsafe_allow_html=True)

# Chat memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

query = st.text_input("💬 Ask a question:")
if query:
    result = qa_chain({"question": query, "chat_history": st.session_state.chat_history})

    # Show chat
    st.markdown(f"<div class='chat-bubble-user'>{query}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='chat-bubble-bot'>{result['answer']}</div>", unsafe_allow_html=True)

    # Show sources
    for doc in result.get("source_documents", []):
        st.markdown(f"<div class='source'>📄 Source: {doc.metadata.get('source', 'Resume')}</div>", unsafe_allow_html=True)

    # Save to history
    st.session_state.chat_history.append((query, result["answer"]))
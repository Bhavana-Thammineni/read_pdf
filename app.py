import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
import tempfile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)

st.title("CHAT WITH PDF")
st.write("Upload a PDF and ask question")

uploaded_file=st.file_uploader("Upload ur PDF", type="pdf")

if uploaded_file is not None:
    st.write(uploaded_file.name)
    st.success("PDF is uploaded successfully!!!!!!!!!")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
       temp_file.write(uploaded_file.read())
       temp_pdf_path = temp_file.name
       
    loader = PyPDFLoader(temp_pdf_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector = embeddings.embed_query(chunks[0].page_content)
    vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
    )
    question = st.text_input("Ask a question from the PDF")
    if question:
      docs = vector_db.similarity_search(question, k=3)
      context = "\n\n".join(
         [doc.page_content for doc in docs]
      )
      prompt = f"""
      You are a helpful AI assistant.
      Answer ONLY using the context below.
      If the answer is not available in the context,
      reply:
      I couldn't find the answer in the uploaded PDF.
      Context:
      {context}
      Question:
      {question}
      """
      with st.spinner("Searching PDF..."):

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
              {
                "role": "user",
                "content": prompt
              }
           ] 
         )

      st.subheader("Answer")
      st.write(response.choices[0].message.content)

    

        
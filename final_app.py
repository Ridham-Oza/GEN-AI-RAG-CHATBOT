"""Calling important linraries of langchain and sreamlit and also 
the NVIDIA endpoints for embedding and chat model. 
Also, the document loader and text splitter for loading and splitting the documents into chunks. 
The combine documents for combining the documents into a single document. The chat prompt template 
for creating the prompt for the chat model. The star output parser for parsing the output of the chat 
model. The retrieval chain for creating the retrieval chain. The FAISS vector store for storing the
embeddings of the documents."""

import streamlit as st
import os
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_community.document_loaders import  PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS

## creation of encvironment variable for nvidia api key and loading the api key from .env file.
from dotenv import load_dotenv
load_dotenv()

## load nvidia api key .\
os.environ["NVIDIA_API_KEY"] = os.getenv("NVIDIA_API_KEY")

## Callling llm model form nvidia
llm = ChatNVIDIA(model = "meta/llama-3.2-3b-instruct")

def vector_embedding():
    if "Vector" not in st.session_state:
        st.session_state.embeddings = NVIDIAEmbeddings()
        st.session_state.loader = PyPDFDirectoryLoader("./DATA")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=50)
        st.session_state.final_docs = st.session_state.text_splitter.split_documents(st.session_state.docs[:30])
        st.session_state.vector_store = FAISS.from_documents(st.session_state.final_docs, st.session_state.embeddings)


st.title("Hey! Ask your Question here...")

prompt = ChatPromptTemplate.from_template("""
                                             Answer the question based on the provided context only.
                                             please provide most accurace resonce based on the question.
                                             <context>
                                             {context}
                                             </context>
                                             Questions: {input} 
                                             """)

prompt1 = st.text_input("Enter your question from document")

if st.button("Document Embedding"):
    vector_embedding()
    st.write("FAISS vector store is ready using NVIDIA Embedding")



import time

if prompt1:
    document_chain = create_stuff_documents_chain(llm,prompt)
    retirever = st.session_state.vector_store.as_retriever()
    retrieval_chain =create_retrieval_chain(retirever, document_chain)
    start = time.process_time()
    responce = retrieval_chain.invoke({"input": prompt1})
    print("responce time:", time.process_time() - start)
    st.write(responce['answer'])

    with st.expander("Document similarity serch"):
        for i, doc in enumerate(responce["context"]):
            st.write(doc.page_content)
            st.write("---------------------------------")












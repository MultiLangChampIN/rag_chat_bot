from dotenv import load_dotenv
load_dotenv()
import os 
os.getenv("GROQ_API_KEY")
os.getenv("GOOGLE_API_KEY")

from langchain_community.document_loaders import PyPDFLoader,PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_community.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

## data in st session state
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded=False

if "agent" not in st.session_state:
    st.session_state.agent=None

if "vector_store" not in st.session_state:
    st.session_state.vector_store=None

if "messages" not in st.session_state:
    st.session_state.messages=[]

def process_document(path):

    ## document loading 
    loader=PyPDFDirectoryLoader(path)
    docs=loader.load()

    ## document splitting in chunk
    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    splitted_docs=splitter.split_documents(docs)

    ## embedding model and llm model
    embeddings=GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    llm=ChatGroq(model='openai/gpt-oss-120b',streaming=True)

    ## vectoreDb
    vector_store=InMemoryVectorStore.from_documents(
        documents=splitted_docs,
        embedding=embeddings
    )
    # tool for data reterival using similarity search
    @tool
    def retriever_context(query:str):
        """
            this tool can help you to retrieve the relevent  data  of the pdf docuements.
        """
        vector_data=vector_store.similarity_search(query=query,k=3)
        context=""
        for data in vector_data:
            context+=data.page_content+"\n\n"

        return context
    


    System_prompt="""
        you are a helpful assistant that responses query using reterieved context. My knowledge base consist of the details of uploaded document. Always use the `retriever_context` tool  for query requiring  external knowledge."""


    memory=InMemorySaver()
    agent=create_agent(
        model=llm,
        tools=[retriever_context],
        checkpointer=memory,
        system_prompt=System_prompt
    )
    st.session_state.agent=agent
    st.session_state.document_uploaded=True


if not  st.session_state.document_uploaded:
    uploaded=st.file_uploader(label="upload pdf file",type=["pdf"],accept_multiple_files=True)
    if uploaded:
        with st.spinner('processing..'):
            path="apps/doc_files/"
            for file in uploaded:
                with open(path + file.name,"wb") as f:
                    f.write(file.getvalue())
            process_document(path)
            st.rerun()

st.subheader("assitant bot")

if st.session_state.document_uploaded and st.session_state.agent:
    for message in st.session_state.messages:
        role=message['role']
        content=message['content']
        st.chat_message(role).markdown(content)

        
    query=st.chat_input("prompt your query regarding uploaded document:")
    if query:
        st.chat_message('user').markdown(query)
        st.session_state.messages.append({"role":"user","content":query})
        response=st.session_state.agent.invoke(
            {"messages":[{"role":"user","content":query}]},
            {"configurable":{"thread_id":"asd124"}}
        )
        answer=response['messages'][-1].content
        st.chat_message('ai').markdown(answer)
        st.session_state.messages.append({'role':'ai','content':answer})
        



# print(response["messages"][-1].content)

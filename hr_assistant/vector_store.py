""" store CHUNK EMBEDDINGS IN FAISS so we can search them later"""


import os
from langchain_community.vectorstores import FAISS
from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model
from hr_assistant.logger import get_logger
logger=get_logger(__name__)
# build vector store using FAISS
def build_vector_store(chunks):
    """ embed every chunk and build a 
    searchable FAISS index in memory"""
    embeddings_model=get_embeddings_model()
    return FAISS.from_documents(chunks,embeddings_model)

#we have to save our vector store
def save_vector_store(vector_store,path:str=config.VECTOR_STORE_PATH)->None:
    """ save the FAISS index locally so 
    we dont have to rebuild it every time"""
    vector_store.save_local(path)

#we have to load the vector store or llm use from saved place right
def load_vector_store(path: str=config.VECTOR_STORE_PATH):
    """ load previously saved FAISS index from locally saved location"""
    embeddings_model=get_embeddings_model()
    return FAISS.load_local(path, embeddings_model, allow_dangerous_deserialization=True)

def vector_store_exists(path: str=config.VECTOR_STORE_PATH)-> bool:
    """ check if a saved FAISS index already exist locally"""
    return os.path.exists(os.path.join(path,"index.faiss"))

def get_retriever(vector_store, k: int = config.TOP_K_RESULTS):
    """Turn a vector store to a retriever that in turn return 
        the top-K matching chunks because AI only knows 
        retriver no vector store and all"""
    logger.info("Creating retriever with top_k=",k)
    return vector_store.as_retriever(search_kwargs={"k":k})
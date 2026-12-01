"""Connects to the llm"""
from langchain_groq import ChatGroq
from hr_assistant import config

def get_llm():
    """Return a groq chat model"""
    return ChatGroq(model=config.LLM_MODEL_NAME,temperature=0)
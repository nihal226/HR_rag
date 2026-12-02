


from langchain_text_splitters import RecursiveCharacterTextSplitter
from hr_assistant import config
from hr_assistant.logger import get_logger
logger = get_logger(__name__)

def split_into_chunks(documens):
    """ 
        split document into small overlapping chunks
    """

    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks=text_splitter.split_documents(documens)
    logger.info("Split documents into chunks",len(chunks))
    return chunks
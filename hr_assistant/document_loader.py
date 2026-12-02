


from langchain_community.document_loaders import TextLoader
from hr_assistant import config
from hr_assistant.logger import get_logger
logger = get_logger(__name__)
def load_document(file_path: str=config.DATA_FILE_PATH):
    logger.info("Loading Document from Document Loader",file_path)
    documents=TextLoader(file_path, encoding="utf-8")
    logger.info("Loaded %d document(s)", len(documents))
    return loader.load()
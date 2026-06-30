import os
from dotenv import load_dotenv
from langchain_openai  import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
import glob


def main():
    print("Hello from rag!")
    load_dotenv()

    knowledge_base_path = "knowledge-base/**/*.pdf"

    """     
    files =  glob.glob(knowledge_base_path,recursive=True)

    entire_knowledge_base = ""
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            text = f.read()
            entire_knowledge_base = "\n\n".join(text)

    print("Length of the entire knowledge base: ", len(entire_knowledge_base))

    tokens = tiktoken.encoding_for_model("gpt-4o-mini").encode(entire_knowledge_base)
    print("Number of tokens in the entire knowledge base: ", len(tokens)) """
    documents = []

    #load the knowledgebase
    folders = glob.glob("knowledge-base/*")
    for folder in folders:
        doc_type = os.path.basename(folder)
        loader = DirectoryLoader(folder, glob="*.pdf", loader_cls=PyPDFLoader)
        folder_docs = loader.load()
        for doc in folder_docs:
            doc.metadata["doc_type"] = doc_type
            documents.append(doc)    
        

    #chunk the knowledgebase
    recursive_text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = recursive_text_splitter.split_documents(documents)
    print("Number of chunks: ", len(chunks))

    #embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    if os.path.exists("chroma_db"):
        vectorestore = Chroma(persist_directory="chroma_db", embedding_function=embeddings).delete_collection()
    else:
        vectorestore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="chroma_db")
    
    collection = vectorestore._collection
    count = collection.count()
    print(count)

    print("Data ingested successfully")
if __name__ == "__main__":
    main()

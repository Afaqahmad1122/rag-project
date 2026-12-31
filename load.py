from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

docs = TextLoader("data/notes.txt").load()

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
store = Chroma(
    collection_name="notes",
    embedding_function=embeddings,
    persist_directory="chroma_db",
)
ids = [f"notes-{i}" for i in range(len(chunks))]
store.add_documents(chunks, ids=ids)

print("chunks:", len(chunks))
print("stored in Chroma:", len(store.get()["ids"]))

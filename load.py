from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

docs = TextLoader("data/notes.txt").load()

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])

print("chunks:", len(chunks))
print("vectors:", len(vectors))
print("numbers per vector:", len(vectors[0]))
print("first 5:", vectors[0][:5])

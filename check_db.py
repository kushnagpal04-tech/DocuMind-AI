from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

db = Chroma(
    collection_name="deep_learning_hf",
    persist_directory="chroma_db_hf",
    embedding_function=embedding_model
)

print("Total stored chunks:", db._collection.count())


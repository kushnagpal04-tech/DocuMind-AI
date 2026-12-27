
import hashlib

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()


# 1. Load PDF
data = PyPDFLoader("document_loaders/deeplearning.pdf")
docs = data.load()

print("Total PDF pages:", len(docs))


# 2. Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

print("Total chunks created:", len(chunks))


# 3. Initialize HuggingFace embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# 4. Create / Connect to NEW Chroma database
vectorstore = Chroma(
    collection_name="deep_learning_hf",
    persist_directory="chroma_db_hf",
    embedding_function=embedding_model
)


# 5. Batch processing
batch_size = 32
total_chunks = len(chunks)

print("\nStarting local embedding process...\n")


# 6. Process chunks
for start in range(0, total_chunks, batch_size):

    batch = chunks[start:start + batch_size]

    ids = []

    for doc in batch:

        unique_text = (
            str(doc.metadata.get("page", ""))
            + doc.page_content
        )

        chunk_id = hashlib.md5(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    # Check already stored chunks
    existing_ids = set(
        vectorstore.get(ids=ids).get("ids", [])
    )

    new_docs = []
    new_ids = []

    for doc, doc_id in zip(batch, ids):

        if doc_id not in existing_ids:
            new_docs.append(doc)
            new_ids.append(doc_id)

    if new_docs:

        vectorstore.add_documents(
            documents=new_docs,
            ids=new_ids
        )

    print(
        f"Processed: {min(start + batch_size, total_chunks)}"
        f" / {total_chunks}"
    )


# 7. Final count
print("\nDatabase creation completed!")

print(
    "Total stored chunks:",
    vectorstore._collection.count()
)

from langchain_community.document_loaders import PyPDFLoader
# token based ke liye library
from langchain_text_splitters import TokenTextSplitter

data=PyPDFLoader("document_loaders/GRU.pdf")
splitter=TokenTextSplitter(
    # means 1000 token aayenge ek chunk me 
    chunk_size=1000,
    chunk_overlap=1
)

docs=data.load()

chunks=splitter.split_documents(docs)
print(chunks[0].page_content)



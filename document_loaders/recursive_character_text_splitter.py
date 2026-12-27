from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

data=PyPDFLoader("document_loaders/GRU.pdf")

splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
)

docs=data.load()

print(docs[0].page_content)




from langchain_community.document_loaders import TextLoader
# spliiting docs into chunks (character based)
from langchain_text_splitters import CharacterTextSplitter

splitter=CharacterTextSplitter(
    # default seperator \n\n h uske hisab se hote h ab mene change kar dia separator now ab simple 10 size k 1 chunk baqn jayega
    separator="",
    chunk_size=10,
    # phechle wale chunk k 1 word repeat hoga bas connection maintain k liye karte h 
    chunk_overlap=1
)

data= TextLoader("document_loaders/note.txt",  encoding="utf-8")



docs=data.load()

chunks=splitter.split_documents(docs)

for i in chunks:
    print(i.page_content)
    print()

   

   

# embedding create karne ke liye 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# vector store karne ke liye
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()
# now y library khud se document generate karne ke liye h 
from langchain_core.documents import Document

docs = [
    Document(page_content="Python is widely used in Artificial Intelligence.", metadata={"source": "AI_book"}),
    Document(page_content="Pandas is used for data analysis in Python.", metadata={"source": "DataScience_book"}),
    Document(page_content="Neural networks are used in deep learning.", metadata={"source": "DL_book"}),
]

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2"
)

#ab me ek vectorestore banunga jisme specify karunga kee aap apne documents ko le lo and embedding kha se create karne h y bhee batane pdta h aur kha pe save karne h ye bhee batayenge
vectorestore=Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    # local storage --> m apne laptop m hee store karunga embedding ko
    # now ek folder create ho jayega chroma-db ke name se 
    persist_directory="chroma-db"

)

# now ek file bane h chroma db ke ander that is sqlite3
# sqlite ke ander kya store ho rahe h 
# document id    metadata   

#   1              {  }

# baake jo file bane h usme embedding store h 
# y sab cheeje isliye store hote h jisse kee kal ko agar similarity search lagane ho to y sab cheeje store rahe 

print("Documents successfully stored in ChromaDB!")

# use retrievers 
# vectore store responsible nahi h ans ke liye LLM h vector store is responsible for retrieving your information 
# k means kitne result chaiye 
result=vectorestore.similarity_search("what is used for data analysis",k=2)

# now if we print same aa rahe h ans do baar because agar m ek baar run karunga so to vector database m aa jayenge  if m dubare run karunga n to dubare aa jayenge aur bilkul same rahenge phechle wale
# now chroma db wale delete karke wapis se run kar lo
for r in result:
    print(r)

# y aage samjhayenge sir
retriver=vectorestore.as_retriever()

docs=retriver.invoke("Explain deep learning")

for d in docs:
    print(d.page_content)


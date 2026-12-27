from langchain_core.documents import Document
from langchain_chroma import  Chroma

# for multiquery y library import karne padegi
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from dotenv import load_dotenv



load_dotenv()

docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]



embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2"
)

vectorstore = Chroma.from_documents(docs, embeddings)

#Search interface create karta hai
#search interface means -> ek aisa mechanism jiske through tum apne Vector Database se questions pooch sakte ho aur relevant documents nikal sakte ho.
retriever = vectorstore.as_retriever()

# we make multiple query using this 
llm = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen"
)



multi_query_retriever = MultiQueryRetriever.from_llm(
    #Matlab jo vector database tumne banaya hai, usi mein generated queries search hongi.
    # Generated queries ko search karne ke liye mera existing Chroma retriever use karo.
    retriever=retriever,
    llm=llm
)

query = "What is gradient descent?"

docs = multi_query_retriever.invoke(query)


print("\nRetrieved Documents:\n")

for doc in docs:
    print(doc.page_content)
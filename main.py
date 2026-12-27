from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# y library isliye kare h kyuki chroma_db ko retrieve bhee to karne h jo hamne create_database.py m banaye the
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

load_dotenv()

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = Chroma(
    collection_name="deep_learning_hf",
    persist_directory="chroma_db_hf",
    embedding_function=embedding_model
)


retriever=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        # similarity search karke phele 10 nikal liye then mmr se 4 nikal liye 
        "fetch_k":10,
        # agar value 0 means bahut jaade diverse result aayenge agar 1 rekh rahe ho to bahut kam result aayenge 
        "lambda_mult":0.5
    }
)

# main model jo m use karunga 
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# prompt template 
# human 2 cheeje de rahe h context jo retriver dega vector database se nikal ke aur jo question phuchne h 

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",

"""You are a question-answering assistant for a PDF.

Rules:
1. Answer using ONLY the provided context.
2. Carefully read all the context before answering.
3. If the answer is available in any part of the context,
   use that information to answer.
4. Combine information from multiple documents if required.
5. If the answer is not available anywhere in the context,
   reply exactly:
   "I could not find the answer in the document."
6. Keep your answer clear and concise.
7. Never use outside knowledge or make up information.
"""


       
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)
print("Rag system created")

print("press 0 to exit")



while True:
    query = input("You :")

    if query == "0":
        break

    docs = retriever.invoke(query)


   
    # Retrieved documents ka context create karna
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    final_prompt = prompt.invoke({
        'context': context,
        'question': query
    })

    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.text}")




    


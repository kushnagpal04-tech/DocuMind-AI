import arxiv
from langchain_community.retrievers import ArxivRetriever

# sir ne nahi kare mere me dikat aa rahe h 
arxiv.Client.query_url_format = "https://export.arxiv.org/api/query?{}"


# create the retrivers
retriver =ArxivRetriever(
    # kitne docs retrieve karne h
    load_max_docs=2,
    # hone par full papers download karne ke bajaye abstracts retrieve karta hai.
    #Abstract means research paper ka short summary.
    get_full_documents=False
    )

# query arvix
docs=retriver.invoke("large language models")

# Arxiv apne research papers ko publicly available rakhta hai. Isliye uski public API bina API key ke access ki ja sakti hai.

# print result
for i,doc in enumerate(docs):
    print("Title",doc.metadata.get("Title"))
    print("Authors",doc.metadata.get("Authors"))
    print("Summary:",doc.page_content[:500])



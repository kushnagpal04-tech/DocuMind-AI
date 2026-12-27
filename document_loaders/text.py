# library to load document 
from langchain_community.document_loaders import TextLoader
# object create ho gaye
#Python, meri notes.txt file ko UTF-8 character encoding ke according read karna.
#UTF-8 ek popular character encoding format hai jo English, Hindi aur bahut saare special characters ko support karta hai.
#Character Encoding = Text characters ko bytes mein represent aur bytes ko wapas readable characters mein convert karne ka standard.
data= TextLoader("document_loaders/notes.txt",  encoding="utf-8")

# structure wise form karne ke liye
docs=data.load()
# print all document inside docs
print(docs)
# print first document inside docs
print(docs[0])
# ab har document me 2 cheeje metadata aur pageecontnet in this we print pagecontent
print(docs[0].page_content)
# docs ke ander kitne document
print(len(docs))
from langchain_chroma import Chroma
from langchain_core.documents import Document
from scipy.spatial.distance import cosine
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

documents = [
    Document(page_content=" 今日は天気がいいから、公園行くか"),
    Document(page_content=" AI技術はほってんしている"),
    Document(page_content=" こーひーおいしい"),
    Document(page_content=" pythonは便利"),
]

db = Chroma.from_documents(documents=documents, embedding=embedding_model)

query = "AIの発展について教えて"

query_embedding = embedding_model.embed_query(query)

result = db.similarity_search_by_vector(query_embedding, k=2)

for doc in result:
    doc_embedding = embedding_model.embed_query(doc.page_content)
    similarity = 1-cosine(query_embedding,doc_embedding)
    print(f"類似度：{doc.page_content}:{similarity}")
    
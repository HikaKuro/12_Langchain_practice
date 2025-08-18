from langchain_openai import OpenAIEmbeddings
from langchain_community.utils.math import cosine_similarity

from dotenv import load_dotenv
load_dotenv()

embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

embeddings1 = embeddings_model.embed_query("AIはどのように機能するか？")
embeddings2 = embeddings_model.embed_query("人工知能の仕組みは？")
embeddings3 = embeddings_model.embed_query("私は美しい？")

similarity_1_2 = cosine_similarity([embeddings1],[embeddings2])
similarity_1_3 = cosine_similarity([embeddings1],[embeddings3])

print(f"similarity_1_2:{similarity_1_2}")
print(f"similarity_1_3:{similarity_1_3}")

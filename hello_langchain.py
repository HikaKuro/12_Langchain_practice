# hello_langchain.py
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")  # 使える任意のモデル名に変更OK
resp = llm.invoke("3行で自己紹介して")
print(resp.content)

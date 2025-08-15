from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")  # 使える任意のモデル名に変更OK

messeges = [
(
   "system"
   "あなたは優秀なPythonの専門家です"
),
("human", "pythonとは何ですか？"),

]

ai_msg = llm.invoke(messeges)

print(ai_msg)

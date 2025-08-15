from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)  # 使える任意のモデル名に変更OK
#temperatureは回答の創造性の調整　数字が大きいほど創造性が高くなる

#PromptTemplate
template= "あなたは優秀なPythonの専門家です.次の質問に答えてください。{question}"

prompt = PromptTemplate(input_variables=["question"], template=template)

#質問を埋め込んでプロンプトを作成する
filled_prompt = prompt.format(question="pythonとは何ですか？")

response = llm.invoke(filled_prompt)
#一回分の入力を与えて、一回分の出力を同期的に受け取る

print(response)

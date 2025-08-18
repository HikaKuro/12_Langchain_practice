from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)  # 使える任意のモデル名に変更OK
#temperatureは回答の創造性の調整　数字が大きいほど創造性が高くなる

#PromptTemplate
template= "あなたは優秀なPythonの専門家です.次の質問に答えてください。{question}"

prompt = PromptTemplate(input_variables=["question"], template=template)


#応答を文字列として解析する
output_perser = StrOutputParser()

chain = prompt | llm | output_perser
# LLMを1回呼び出す
response = chain.invoke({"question": "Pythonとは何ですか？"})

print(response)

# このパイプライン構文は LangChain の Runnable 機能。
# 左から右へ処理を順番に渡していく「データフロー」を定義している。
# 具体的には：
# 1. prompt     : PromptTemplate → 入力辞書の値を埋め込み、最終的なプロンプト文字列を生成
# 2. llm        : ChatOpenAI → プロンプト文字列を LLM に渡し、AIMessage 形式の応答を受け取る
# 3. output_parser : StrOutputParser → AIMessage から .content 部分だけを抽出して純粋な文字列として返す
#
# このように定義した chain は chain.invoke({"question": "..."}) のように呼び出せば、
# 一連の処理がまとめて実行される。
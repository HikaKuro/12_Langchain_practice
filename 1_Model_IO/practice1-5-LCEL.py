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
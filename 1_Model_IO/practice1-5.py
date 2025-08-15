from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)  # 使える任意のモデル名に変更OK
#temperatureは回答の創造性の調整　数字が大きいほど創造性が高くなる

#PromptTemplate
template=ChatPromptTemplate(
    [
        ("system", "あなたは優秀なPythonの専門家です."),
        ("human", "{user_input}"),
    ])

#ユーザー入力を埋め込み
prompt_value = template.invoke(
    {
        "user_input":"Pythonとは何ですか？"
    }
)

# LLMを1回呼び出す
response = llm.invoke(prompt_value)

#応答を文字列として解析する
output_perser = StrOutputParser()
persed_response = output_perser.invoke(response)

print(persed_response)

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

# StrOutputParser は LangChain の出力パーサークラスの1つ。
# 主な特徴：
# 1. **LLMの出力を純粋な文字列として返す**
#    - ChatOpenAI や PromptTemplate の結果（AIMessageやPromptValueなど）から
#      .content 部分だけを抽出して返す
#
# 2. **形式変換を行わないシンプルなパーサー**
#    - JSONや構造化データに変換するOutputParserと違い、
#      出力をそのままテキストとして利用できる
#
# 3. **チェーンに組み込みやすい**
#    - prompt | llm | StrOutputParser() のように繋げて、
#      常に文字列で受け取れるようにする
#
# 4. **用途**
#    - 生成テキストのまま表示したい場合
#    - 後段で正規表現や自然言語処理をかけたい場合
#
# 実務では、出力を加工せず使うときやデバッグ時に便利。
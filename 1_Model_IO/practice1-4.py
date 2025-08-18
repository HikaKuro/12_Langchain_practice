from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)  # 使える任意のモデル名に変更OK
#temperatureは回答の創造性の調整　数字が大きいほど創造性が高くなる

#PromptTemplate
template=ChatPromptTemplate(
    [
        ("system", "あなたは優秀なPythonの専門家です.")
        ("human", "{user_input}")
    ])

#ユーザー入力を埋め込み
prompt_value = template.invoke(
    {
        "user_input":"Pythonとは何ですか？"
    }
)

response = llm.invoke(prompt_value)
#一回分の入力を与えて、一回分の出力を同期的に受け取る

print(response)

# ChatPromptTemplate は LangChain のプロンプト設計クラス。
# 主な特徴：
# 1. **チャット形式のプロンプトをテンプレート化**できる
#    - system / human / ai など役割ごとにメッセージを定義
#    - プレースホルダ（例: {topic}）に変数を埋め込んで再利用可能
#
# 2. **変数バインディングの自動化**
#    - .format() や .format_messages() で引数を渡すと
#      事前に定義したテンプレ構造に沿って埋め込み
#
# 3. **LangChain の Runnable と組み合わせやすい**
#    - prompt | llm | parser のようにチェーンに組み込める
#    - ChatOpenAI と直接接続して .invoke() や .stream() 可能
#
# 4. **役割と内容を明示**
#    - "system", "user", "assistant" などの役割を明確化
#    - プロンプト設計の再現性・保守性が高まる
#
# 実務では、ハードコードした文字列よりも ChatPromptTemplate を使うことで
# プロンプトの変更・多言語化・パラメータ差し替えが容易になる。
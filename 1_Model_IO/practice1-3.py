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

# PromptTemplate は LangChain における「単一メッセージ形式のプロンプト設計クラス」。
# 主な特徴：
# 1. **1つの文字列プロンプトをテンプレート化**
#    - プレースホルダ（例: {topic}, {language}）に変数を埋め込み可能
#    - format() や format_prompt() で値を代入して使う
#
# 2. **チャット形式ではなく、単発のテキスト入力向け**
#    - ChatPromptTemplate が複数役割（system, userなど）を扱うのに対し、
#      PromptTemplate はシンプルに1つのテキストプロンプトだけを扱う
#
# 3. **チェーン化が容易**
#    - LLMや出力パーサーと組み合わせて prompt | llm の形で利用できる
#
# 4. **用途**
#    - 簡単な質問応答
#    - テキスト生成（文章・コード・要約など）
#    - 変数部分だけ差し替えるバッチ処理
#
# 実務では、単純な1文プロンプトやテンプレ化した文章生成に便利。
# 会話や役割分けが必要なら ChatPromptTemplate を使う。
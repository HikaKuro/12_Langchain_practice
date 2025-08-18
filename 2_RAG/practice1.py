from langchain_community.document_loaders import PyPDFLoader
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()

main_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(main_path)

#PDF読み込み
loader = PyPDFLoader("トレーニング_1.pdf")
documents = loader.load()

#PDFのテキスト統合
whole_document = "".join([page.page_content for page in documents])

llm = ChatOpenAI(model="gpt-4o-mini")  # 使える任意のモデル名に変更OK

# プロンプトテンプレート
template = """
あなたはPDFドキュメントに基づいて質問に答えるアシスタント。以下のドキュメントに基づいて質問に答えよ

ドキュメント：{document}

質問：{question}

答え：

"""

prompt = PromptTemplate(input_variables=["document","question"],template=template)

#チャットボット
def chatbot(question):
    filled_prompt = prompt.format(document=whole_document, question=question)

    response = llm.invoke(filled_prompt)

    return response

question = "初心者のおすすめトレーニングは？"
response = chatbot(question)
print(response)


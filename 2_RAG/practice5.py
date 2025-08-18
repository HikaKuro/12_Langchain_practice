from langchain_community.document_loaders import PyPDFLoader
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

# 作業ディレクトリをこのファイルの場所に
main_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(main_path)

# 1) PDF読み込み
loader = PyPDFLoader("トレーニング_1.pdf")
documents = loader.load()  # List[Document] (page単位)

# 2) 埋め込み & ベクタDB
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma.from_documents(documents=documents, embedding=embeddings_model)

# 3) 生成モデル
llm = ChatOpenAI(model="gpt-4o-mini")

# 4) プロンプト（プレースホルダ名を {document} / {question} に統一）
template = """あなたはPDFドキュメントに基づいて質問に答えるアシスタントです。
可能な限りドキュメントの内容に忠実に回答してください。分からない場合は「不明」と答えてください。

【ドキュメント抜粋】
{document}

【質問】
{question}

【回答】"""
prompt = PromptTemplate(input_variables=["document", "question"], template=template)

def chatbot(question: str) -> str:
    # 5) 近いページを取得（テキスト検索で十分：ベクタ生成はChroma側が自動）
    #    ※「自前でクエリ埋め込み→by_vector」も可だが、まずは↓が簡単
    topk = 3
    results = db.similarity_search(question, k=topk)  # List[Document]

    # 6) スニペット文字列に整形（長すぎ対策で各抜粋を適度に切る）
    def clip(txt, n=800):
        return txt if len(txt) <= n else txt[:n] + "…"
    snippet = "\n\n---\n\n".join(
        f"[p{r.metadata.get('page', '?')}] {clip(r.page_content)}"
        for r in results
    )

    # 7) プロンプトを埋めて生成
    filled = prompt.format(document=snippet, question=question)
    resp = llm.invoke(filled)  # AIMessage
    return resp.content

# 動作確認
question = "初心者にお勧めの自重トレーニングメニューを立てて"
answer = chatbot(question)
print(answer)

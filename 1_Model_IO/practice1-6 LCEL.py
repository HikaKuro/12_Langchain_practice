from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)  # 使える任意のモデル名に変更OK
#temperatureは回答の創造性の調整　数字が大きいほど創造性が高くなる

#自分で作ったクラス
class TranslatedWords(BaseModel):
    english:str = Field(description="english")
    french:str  = Field(description="french")
    chinese:str = Field(description="chinese")

query = "こんにちは"
parser = JsonOutputParser(pydantic_object=TranslatedWords)

prompt = PromptTemplate(
    template="指定した言語に翻訳してください\n{format_instructions}\n{query}\n",
    input_variables=["query"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | model | parser

results = chain.invoke({"query":query})

#query_prompt = prompt.invoke({"query":query})
#output = model.invoke(query_prompt)
#persed_response = parser.invoke(output)

print(results)
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_tavily import TavilySearch

search_tool = TavilySearch(max_result = 5)

model = ChatGroq(model="openai/gpt-oss-120b")

prompt = ChatPromptTemplate.from_template("""
     you are a helpful ai assistant,
     summarize the following news into clear bullet points
     {news}""")

parser = StrOutputParser()

chain = prompt | model | parser

news_result = search_tool.run("latest news on ai")

result = chain.invoke({"news": news_result})

print(result)


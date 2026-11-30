from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_groq import ChatGroq


model = ChatGroq(model="openai/gpt-oss-120b")

code_prompt = ChatPromptTemplate.from_messages([
    ("system","you are a code generator"),
    ("human","{topic}")
]
)

explain_prompt = ChatPromptTemplate.from_messages([
    ("system","you are a helpful assistant who has to explain the code"),
    ("human","Explain the following code in simple words:\n{code}")
]
)

parser = StrOutputParser()

seq = code_prompt | model | parser

seq2 = RunnableParallel(
    {
"code" : RunnablePassthrough(),
"explanation": explain_prompt | model | parser 

    }
)

chain = seq | seq2

result = chain.invoke({"topic": "please write a code for palindrome in python"})

print (result['code'])
print()
print(result['explanation'])
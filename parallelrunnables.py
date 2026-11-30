
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

model = ChatGroq(model="openai/gpt-oss-120b")

short_prompt = ChatPromptTemplate.from_template(
    "Explain the {topic} in only 2 lines"
)

detailed_prompt = ChatPromptTemplate.from_template(
    "Explain the {topic} in a very detailed manner"
)

parser = StrOutputParser()

chains = RunnableParallel({
    "SHORT": RunnableLambda(lambda x: x["SHORT"]) | short_prompt | model | parser,
    "DETAILED": RunnableLambda(lambda x: x["DETAILED"]) | detailed_prompt | model | parser
})

result = chains.invoke({
    "SHORT": {"topic": "machine learning"},
    "DETAILED": {"topic": "deep learning"}
})

print("SHORT EXPLANATION:")
print(result["SHORT"])

print("\nDETAILED EXPLANATION:")
print(result["DETAILED"])


## IF THE TOPIC IS DIFFERENT FOR BOTH LINES USE THIS CODE
'''
result = chains.invoke({

'SHORT':{"topic1" : "machine learning"},
'DETAILED':{"topic2" : "deep learning"}

}
)
'''

## IF THE TOPIC IS SAME FOR BOTH LINES USE THE BELOW CODE 
result = chains.invoke({"topic" : "Machine learning"})
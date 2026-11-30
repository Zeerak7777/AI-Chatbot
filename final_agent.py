from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import ToolMessage,HumanMessage
from tavily import TavilyClient
from langchain.agents import create_agent

## -------------------------------Creating TOOLS-------------------------------------------------------

## --------------------------CREATING THE FIRST TOOL GET WEATHER-----------------------------------
@tool
def get_weather(city: str) -> str:
    """Get current weather of the city"""

    API_KEY = os.getenv("OPENWEATHER_API_KEY")

    if not API_KEY:
        return "Error: OpenWeather API key not found in .env"

    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

    response = requests.get(url)
    data = response.json()

    if response.status_code != 200:
        return f"Error: {data.get('message', 'something went wrong')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"Weather in {city}: {desc}, {temp} degree Celsius"


print(get_weather.invoke({"city": ""}))


# --------------------CREATING THE SECOND TOOL USING TAVILY TO GET CURRENT NEWS----------------------

tavily_client = TavilyClient(api_key = os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city:str)->str:
    """get the latest news of the city"""
    response = tavily_client.search(
    query = f"latest news in {city}",
    search_depth = "basic",
    max_results = 5
    )

    results = response.get("results",[])

    if not results :
        return f"no news for {city}"


    news_list = []

    for i in results:
        title = i.get("title")
        url = i.get("url")
        snippet = i.get("content")
        news_list.append(f" Title :{title}, url link :{url}, content :{snippet[:100]}")

    return f"Latest news in {city} : \n\n" + "\n\n".join(news_list)

print(get_news.invoke(""))

# ------------------------MODEL SELECTION--------------------------------

llm = ChatGroq(model = "openai/gpt-oss-120b")

## ---------------Creating an AGENT INSTEAD OF BINDING THE TOOL SEPARATELY IT AUTOMATES IT.--------------

agent = create_agent(
    llm,
    tools=[get_weather,get_news],
    system_prompt="you are a helpful city assitant"

)

print("city agent, Type 0 to exit")

while True:
    user_input = input("YOU : ")
    if user_input == "0":
        break
    result= agent.invoke(
        {
            "messages" : [{"role":"user" , "content": user_input}]

        }
    )
    print("BOT :" ,result["messages"][-1].content)



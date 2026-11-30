
from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import ToolMessage,HumanMessage
from tavily import TavilyClient
## Creating TOOLS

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


# Tavily tool news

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


llm = ChatGroq(model = "openai/gpt-oss-120b")

tools = {
    "get_weather" : get_weather,
    "get_news" : get_news 
}

llm_with_tool = llm.bind_tools([get_weather,get_news])

# Agent loop - VERY IMPORTANT ALL DONE MANUALLY


messages = []

print("City Intelligence System")
print("Type 0 to exit")

while True :
    user_input = input("YOU : ")
    if user_input == "0" :
        break
    messages.append(HumanMessage(content = user_input))
    
    while True:
        result = llm_with_tool.invoke(messages)
        messages.append(result)

        # if tool is required or not 

        if result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call["name"]

                # HUMAN IN THE LOOP

                confirm= input("agent wants to call {tool_name} approve yes/no")
                if confirm.lower() != "yes":
                    print("tool call denied")
                    break
                #execute tool
                tool_result = tools[tool_name].invoke(tool_call)
                messages.append(ToolMessage(
                    content = tool_result,
                    tool_call_id = tool_call["id"]

                ))

            continue
        else:
            print(result.content)
            break
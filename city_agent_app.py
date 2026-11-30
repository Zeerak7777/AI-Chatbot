from dotenv import load_dotenv
load_dotenv()

import os
import requests
import streamlit as st

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import ToolMessage, HumanMessage
from tavily import TavilyClient
from langchain.agents import create_agent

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


tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def get_news(city: str) -> str:
    """get the latest news of the city"""
    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=5
    )

    results = response.get("results", [])

    if not results:
        return f"no news for {city}"

    news_list = []

    for i in results:
        title = i.get("title")
        url = i.get("url")
        snippet = i.get("content")
        news_list.append(f" Title :{title}, url link :{url}, content :{snippet[:100]}")

    return f"Latest news in {city} : \n\n" + "\n\n".join(news_list)


@st.cache_resource
def build_agent():
    llm = ChatGroq(model="openai/gpt-oss-120b")
    return create_agent(
        llm,
        tools=[get_weather, get_news],
        system_prompt="you are a helpful city assitant"
    )


agent = build_agent()

# ═════════════════════════════════════════════════════════════════════════════
#  UI

st.set_page_config(page_title="City Desk", page_icon="🧭", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=DM+Sans:wght@400;500;600&display=swap');

:root{
  --fog:#E9EEF0;  --paper:#F7F9F9;  --ink:#14232E;
  --harbor:#2F5D7C;  --buoy:#F2B632;  --sage:#8FB5A3;  --mute:#5F7380;
}
html, body, [class*="css"], .stApp { font-family:'DM Sans', system-ui, sans-serif; color:var(--ink); }
.stApp { background:var(--fog); }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
.block-container { padding-top:2.2rem; max-width:760px; }

/* ── masthead ── */
.mast { display:flex; align-items:flex-end; justify-content:space-between;
        border-bottom:3px solid var(--ink); padding-bottom:.9rem; margin-bottom:1.4rem; }
.mast h1 { font-family:'Bricolage Grotesque', sans-serif; font-weight:800;
           font-size:3rem; line-height:.95; letter-spacing:-.03em; margin:0; color:var(--ink); }
.mast p { margin:0; color:var(--mute); font-size:.95rem; max-width:15rem; text-align:right; }
.dot { display:inline-block; width:.8rem; height:.8rem; border-radius:50%;
       background:var(--buoy); margin-left:.35rem; }

/* ── empty state ── */
.empty { background:var(--paper); border-left:6px solid var(--harbor);
         padding:1.4rem 1.6rem; border-radius:4px; margin:1rem 0 1.4rem; }
.empty h3 { font-family:'Bricolage Grotesque', sans-serif; margin:0 0 .4rem; font-size:1.5rem; }
.empty p { margin:0; color:var(--mute); line-height:1.55; }

/* ── chat bubbles ── */
[data-testid="stChatMessage"] { background:var(--paper); border-radius:14px 14px 14px 3px;
        padding:1rem 1.2rem; margin-bottom:.9rem; border:1px solid #d5dee2; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background:var(--ink); color:var(--paper); border-radius:14px 14px 3px 14px; border-color:var(--ink); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) * { color:var(--paper); }
[data-testid="stChatMessage"] a { color:var(--harbor); font-weight:600; }

.chips { margin-top:.7rem; display:flex; gap:.4rem; flex-wrap:wrap; }
.chip { font-size:.78rem; font-weight:600; padding:.18rem .65rem; border-radius:99px;
        background:#E3EFE9; color:#2E5A48; border:1px solid var(--sage); }

/* ── input ── */
[data-testid="stChatInput"] { border:2px solid var(--ink); border-radius:12px; background:var(--paper); }
[data-testid="stChatInput"] textarea { font-family:'DM Sans', sans-serif; }

/* ── sidebar ── */
section[data-testid="stSidebar"] { background:var(--ink); }
section[data-testid="stSidebar"] * { color:var(--paper); }
section[data-testid="stSidebar"] h2 { font-family:'Bricolage Grotesque', sans-serif; font-size:1.4rem; }
section[data-testid="stSidebar"] input { color:var(--ink) !important; background:var(--paper) !important; }
section[data-testid="stSidebar"] .stButton > button {
        width:100%; background:transparent; border:1.5px solid var(--sage);
        color:var(--paper); border-radius:8px; font-weight:600; padding:.55rem; }
section[data-testid="stSidebar"] .stButton > button:hover { background:var(--buoy); color:var(--ink); border-color:var(--buoy); }
section[data-testid="stSidebar"] .stButton > button:focus-visible { outline:3px solid var(--buoy); outline-offset:2px; }

@media (max-width:640px){
  .mast { flex-direction:column; align-items:flex-start; gap:.6rem; }
  .mast h1 { font-size:2.3rem; }
  .mast p { text-align:left; }
}
@media (prefers-reduced-motion:reduce){ *{ transition:none !important; animation:none !important; } }
</style>
""",
    unsafe_allow_html=True,
)

# ── state ────────────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []      # {"role", "content", "tools"}
if "queued" not in st.session_state:
    st.session_state.queued = None

# ── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Quick lookup")
    city = st.text_input("City", placeholder="e.g. Mumbai", label_visibility="collapsed")
    if st.button("Check weather"):
        if city.strip():
            st.session_state.queued = f"What's the weather in {city.strip()}?"
    if st.button("Get latest news"):
        if city.strip():
            st.session_state.queued = f"Latest news in {city.strip()}"
    if st.button("Weather and news"):
        if city.strip():
            st.session_state.queued = f"Give me the weather and the latest news in {city.strip()}"
    st.markdown("---")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.session_state.queued = None
        st.rerun()
    st.caption("Powered by Groq, OpenWeather and Tavily.")

# ── masthead ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="mast">
  <h1>City Desk<span class="dot"></span></h1>
  <p>Weather and headlines for any city, one question away.</p>
</div>
""",
    unsafe_allow_html=True,
)

if not st.session_state.history:
    st.markdown(
        """
<div class="empty">
  <h3>Ask about a city</h3>
  <p>Try “What's the weather in Delhi?” or “Latest news in London”. You can also pick a city
  in the sidebar and use a quick lookup.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render(role, content, tools=None):
    with st.chat_message(role, avatar="🧭" if role == "assistant" else "🙂"):
        st.markdown(content)
        if tools:
            chips = "".join(f'<span class="chip">{t}</span>' for t in tools)
            st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)


for m in st.session_state.history:
    render(m["role"], m["content"], m.get("tools"))

# ── input handling ───────────────────────────────────────────────────────────
typed = st.chat_input("Ask about weather or news in a city")
user_input = typed or st.session_state.queued
st.session_state.queued = None

if user_input:
    st.session_state.history.append({"role": "user", "content": user_input})
    render("user", user_input)

    with st.chat_message("assistant", avatar="🧭"):
        with st.spinner("Checking sources…"):
            try:
                result = agent.invoke(
                    {"messages": [{"role": "user", "content": user_input}]}
                )
                reply = result["messages"][-1].content

                # which tools did the agent call this turn
                used = []
                for msg in result["messages"]:
                    for call in getattr(msg, "tool_calls", None) or []:
                        label = {"get_weather": "Weather lookup", "get_news": "News search"}.get(
                            call["name"], call["name"]
                        )
                        if label not in used:
                            used.append(label)
            except Exception as e:
                reply = f"Something went wrong while contacting the agent: `{e}`. Check your API keys in `.env` and try again."
                used = []

        st.markdown(reply)
        if used:
            chips = "".join(f'<span class="chip">{t}</span>' for t in used)
            st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)

    st.session_state.history.append({"role": "assistant", "content": reply, "tools": used})
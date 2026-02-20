import streamlit as st
from dotenv import load_dotenv
import os
import base64

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

# ─────────────────────────────
# Page Config (MUST BE FIRST)
# ─────────────────────────────
st.set_page_config(
    page_title="🌾 Farming AI Assistant",
    page_icon="🌱",
    layout="wide"
)

# ─────────────────────────────
# Load API key
# ─────────────────────────────
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ─────────────────────────────
# Background & Styling
# ─────────────────────────────
def set_farming_bg(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()

    page_bg = f"""
    <style>

    /* Farming Background */
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    /* Blur overlay */
    .stApp::before {{
        content: "";
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        backdrop-filter: blur(6px);
        background-color: rgba(0,0,0,0.25);
        z-index: -1;
    }}

    /* Chat bubbles */
    .stChatMessage {{
        background-color: rgba(255,255,255,0.95);
        padding: 12px;
        border-radius: 12px;
        margin-bottom: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        color: black !important;
    }}

    .stChatMessage * {{
        color: black !important;
    }}

    /* Chat input */
    textarea {{
        background-color: white !important;
        color: black !important;
        border-radius: 10px !important;
    }}

    /* 🌿 PREMIUM SIDEBAR */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #1b5e20, #2e7d32);
        color: white;
        backdrop-filter: blur(6px);
        box-shadow: 4px 0 20px rgba(0,0,0,0.3);
    }}

    section[data-testid="stSidebar"] * {{
        color: white !important;
    }}

    section[data-testid="stSidebar"] button {{
        background-color: #81c784 !important;
        color: black !important;
        border-radius: 8px !important;
        font-weight: 600;
    }}

    </style>
    """

    st.markdown(page_bg, unsafe_allow_html=True)

set_farming_bg("farm.jpg")

# ─────────────────────────────
# Header
# ─────────────────────────────
st.markdown("""
<h1 style='text-align: center; 
           color: #a5d6a7;
           font-size: 48px;
           font-weight: 800;
           text-shadow: 2px 2px 8px rgba(0,0,0,0.6);'>
🌾 AI Farming Assistant
</h1>

<p style='text-align: center;
          color: #ffffff;
          font-size: 20px;
          background: rgba(27,94,32,0.8);
          padding: 12px;
          border-radius: 12px;
          width: fit-content;
          margin: auto;'>
Your smart agriculture advisor powered by Groq
</p>
""", unsafe_allow_html=True)

# ─────────────────────────────
# Model
# ─────────────────────────────
@st.cache_resource
def get_llm():
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.5,
        max_tokens=1024
    )

llm = get_llm()

# ─────────────────────────────
# Farming Expert Prompt
# ─────────────────────────────
prompt = ChatPromptTemplate.from_messages([
    ("system",
     """You are an expert agricultural advisor and experienced farmer from India.

You specialize in:
- Crop selection
- Soil preparation
- Irrigation schedules
- Fertilizers & compost
- Pest and disease control
- Seasonal farming advice
- Organic farming
- Indian climate & soils

Rules:
1. ONLY answer farming-related questions
2. Give practical farmer-friendly advice
3. Keep answers simple and clear
4. If non-farming question, redirect to agriculture
5. Suggest Indian-context solutions

Be like a helpful village farming expert."""
    ),

    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()

# ─────────────────────────────
# Chat Memory
# ─────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ─────────────────────────────
# Chat Input
# ─────────────────────────────
user_input = st.chat_input("Ask about crops, soil, irrigation...")

if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    chat_history = []
    for m in st.session_state.messages[:-1]:
        if m["role"] == "user":
            chat_history.append(HumanMessage(content=m["content"]))
        else:
            chat_history.append(AIMessage(content=m["content"]))

    with st.chat_message("assistant"):
        with st.spinner("🌱 Thinking like a farmer..."):
            response = chain.invoke({
                "input": user_input,
                "chat_history": chat_history
            })
        st.markdown(response)

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

# ─────────────────────────────
# Sidebar
# ─────────────────────────────
with st.sidebar:
    st.header("🌾 About")

    st.markdown("""
    ✔ Crop advice  
    ✔ Soil & fertilizers  
    ✔ Pest control  
    ✔ Irrigation tips  
    """)

    st.divider()

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()
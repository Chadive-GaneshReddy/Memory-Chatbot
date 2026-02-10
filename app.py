import streamlit as st
from dotenv import load_dotenv
import os

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

st.markdown("""
<style>

/* Reduce blur so text is readable */
.stApp::before {
    backdrop-filter: blur(3px) !important;
    background-color: rgba(0,0,0,0.05) !important;
}

/* SOLID WHITE CHAT BOX */
.stChatMessage {
    background-color: white !important;
    color: black !important;
    opacity: 1 !important;
    border-radius: 12px;
    padding: 12px;
}

/* Force ALL text black */
.stChatMessage * {
    color: black !important;
    opacity: 1 !important;
}

/* Chat input box */
textarea {
    background-color: white !important;
    color: black !important;
}

/* Subtitle badge fix */
p {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)



# ─────────────────────────────
# Load API key
# ─────────────────────────────
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


import base64
import streamlit as st

def set_farming_bg(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()

    page_bg = f"""
    <style>

    /* Blurred farming background */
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
        backdrop-filter: blur(8px);
        background-color: rgba(0,0,0,0.2);
        z-index: -1;
    }}

    /* White chat boxes */
    .stChatMessage {{
        background-color: rgba(255,255,255,0.95);
        padding: 12px;
        border-radius: 12px;
        margin-bottom: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: rgba(255,255,255,0.85);
    }}

    </style>
    """

    st.markdown(page_bg, unsafe_allow_html=True)

# Call it
set_farming_bg("farm.jpg")


# ─────────────────────────────
# Streamlit UI
# ─────────────────────────────
st.set_page_config(
    page_title="🌾 Farming AI Assistant",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<h1 style='text-align: center; 
           color: #2e7d32;
           font-size: 48px;
           font-weight: 800;
           text-shadow: 2px 2px 6px rgba(0,0,0,0.3);'>
🌾 AI Farming Assistant
</h1>

<p style='text-align: center;
          color: #f1f8e9;
          font-size: 20px;
          background: rgba(46,125,50,0.7);
          padding: 10px;
          border-radius: 10px;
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

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ─────────────────────────────
# Chat Input
# ─────────────────────────────
user_input = st.chat_input("Ask about crops, soil, irrigation...")

if user_input:
    # Save user msg
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    # Convert history
    chat_history = []
    for m in st.session_state.messages[:-1]:
        if m["role"] == "user":
            chat_history.append(HumanMessage(content=m["content"]))
        else:
            chat_history.append(AIMessage(content=m["content"]))

    # Generate reply
    with st.chat_message("assistant"):
        with st.spinner("🌱 Thinking like a farmer..."):
            response = chain.invoke({
                "input": user_input,
                "chat_history": chat_history
            })
        st.markdown(response)

    # Save bot reply
    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

# ─────────────────────────────
# Sidebar
# ─────────────────────────────
with st.sidebar:
    st.header("🌾 About")
    st.write(
        "This AI helps farmers with:\n"
        "- Crop advice\n"
        "- Soil & fertilizers\n"
        "- Pest control\n"
        "- Irrigation tips"
    )

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

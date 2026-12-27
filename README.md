# AI Farming Assistant

A memory-enabled chatbot that answers questions on crop management, soil health, fertilizers, pest control and irrigation.

## Features
- Remembers the conversation during a session
- Gives farming guidance using a Groq-hosted LLM
- Clear Chat to reset the session

## Tech Stack
Python, Streamlit, LangChain, Groq

## Run Locally
1. `pip install -r requirements.txt`
2. Create a `.env` file containing `GROQ_API_KEY=your_key`
3. `streamlit run app.py`

*AI-generated advice should be verified with an agriculture expert.*

from dotenv import load_dotenv
import os

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

# Load environment variables (GROQ_API_KEY should be in .env)
load_dotenv()

# LLM ── pick any fast Groq model you like
# LLM ── updated to current best 70B model on Groq (Feb 2026)
llm = ChatGroq(
    model="llama-3.3-70b-versatile",          # ← this is the one
    # Alternative fast & cheap option: "llama-3.1-8b-instant"
    temperature=0.7,
    max_tokens=1024,
)

# Prompt template (same structure, just cleaner)
prompt = PromptTemplate.from_template(
    """You are a friendly and concise AI chatbot.
You remember past conversations and respond naturally, taking previous context into account.

Conversation history:
{history}

User: {input}
Assistant:"""
)

# In-memory chat history (single session for simplicity)
# If you want multiple users → use a dict of session_id → InMemoryChatMessageHistory
chat_history = InMemoryChatMessageHistory()

# Chain with memory
chain = RunnableWithMessageHistory(
    prompt | llm,
    # This function returns the same history object for every "session"
    lambda session_id: chat_history,
    input_messages_key="input",
    history_messages_key="history",
)

def get_response(user_input: str) -> str:
    """
    Get chatbot response with conversation memory.
    """
    response = chain.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": "standalone_user_session"}}
        # You can change "standalone_user_session" to a real user ID later
    )
    return response.content.strip()


# ── Optional: quick test in terminal ────────────────────────────────
if __name__ == "__main__":
    print("Chatbot ready! Type 'exit' to quit.\n")
    
    while True:
        user_msg = input("You: ").strip()
        if user_msg.lower() in ("exit", "quit", "bye"):
            print("Goodbye!")
            break
            
        answer = get_response(user_msg)
        print("Bot :", answer)
        print("-" * 50)
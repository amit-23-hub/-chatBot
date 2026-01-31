import streamlit as st
import requests
import json
from typing import List, Dict

# Page configuration
st.set_page_config(
    page_title="ML Interview Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API endpoint
API_URL = "http://localhost:8000"

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "initialized" not in st.session_state:
    st.session_state.initialized = False

def initialize_rag():
    """Initialize RAG system"""
    try:
        response = requests.post(f"{API_URL}/initialize")
        if response.status_code == 200:
            return True
        return False
    except Exception as e:
        st.error(f"Error connecting to API: {e}")
        return False

def chat_with_assistant(message: str) -> Dict:
    """Send message to FastAPI backend"""
    try:
        # Prepare conversation history
        conversation_history = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in st.session_state.messages[-10:]  # Last 10 messages
        ]
        
        payload = {
            "message": message,
            "conversation_history": conversation_history
        }
        
        response = requests.post(
            f"{API_URL}/chat",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            return {"response": f"Error: {response.status_code}", "sources": []}
    
    except requests.exceptions.ConnectionError:
        return {"response": "❌ Cannot connect to API. Please make sure the FastAPI server is running on port 8000.", "sources": []}
    except Exception as e:
        return {"response": f"Error: {str(e)}", "sources": []}

# Sidebar
with st.sidebar:
    st.title("🤖 ML Interview Assistant")
    st.markdown("---")
    
    st.subheader("📚 About")
    st.markdown("""
    This chatbot helps you prepare for ML interviews by:
    - Answering technical questions
    - Explaining ML concepts
    - Providing coding examples
    - Sharing interview tips
    """)
    
    st.markdown("---")
    
    if st.button("🔄 Initialize Knowledge Base", use_container_width=True):
        with st.spinner("Initializing RAG system..."):
            if initialize_rag():
                st.success("Knowledge base initialized!")
                st.session_state.initialized = True
            else:
                st.error("Failed to initialize knowledge base")
    
    st.markdown("---")
    
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.markdown("""
    - Ask about ML algorithms, concepts, or coding problems
    - Request explanations with examples
    - Ask for interview preparation tips
    - Try questions like:
      - "Explain gradient descent"
      - "What is overfitting?"
      - "How does random forest work?"
    """)

# Main chat interface
st.title("🤖 ML Interview Assistant")
st.markdown("Ask me anything about machine learning interviews!")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show sources if available
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            with st.expander("📚 Sources"):
                for source in message["sources"]:
                    st.markdown(f"- {source}")

# Chat input
if prompt := st.chat_input("Ask a question about ML interviews..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response_data = chat_with_assistant(prompt)
            response = response_data.get("response", "Sorry, I couldn't generate a response.")
            sources = response_data.get("sources", [])
            
            st.markdown(response)
            
            # Display sources
            if sources:
                with st.expander("📚 Sources"):
                    for source in sources:
                        st.markdown(f"- {source}")
    
    # Add assistant response to chat
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "sources": sources
    })

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>Powered by Gemini AI + RAG</div>",
    unsafe_allow_html=True
)


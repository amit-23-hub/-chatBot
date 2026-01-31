import google.generativeai as genai
import os
from typing import List, Optional

class GeminiClient:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        genai.configure(api_key=api_key)
        # Use gemini-2.5-flash (latest, fast) or gemini-pro-latest for compatibility
        # Available: gemini-2.5-flash, gemini-2.5-pro, gemini-pro-latest, gemini-flash-latest
        self.model = genai.GenerativeModel('gemini-2.5-flash')
    
    def generate_response(
        self, 
        user_message: str, 
        context: str = "", 
        conversation_history: Optional[List[dict]] = None
    ) -> str:
        """
        Generate response using Gemini with RAG context
        """
        # Build system prompt
        system_prompt = """You are an expert ML Interview Assistant. Your role is to help candidates prepare for machine learning interviews by:
1. Answering technical questions about ML concepts, algorithms, and best practices
2. Providing clear explanations with examples
3. Helping with coding problems and solutions
4. Offering interview tips and strategies

Use the provided context from the knowledge base to give accurate and helpful answers. If the context doesn't contain relevant information, use your knowledge to provide a helpful response."""

        # Build the full prompt
        prompt_parts = [system_prompt]
        
        if context:
            prompt_parts.append(f"\n\nRelevant Context:\n{context}")
        
        # Add conversation history if available
        if conversation_history:
            for msg in conversation_history[-5:]:  # Last 5 messages for context
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "user":
                    prompt_parts.append(f"\nUser: {content}")
                elif role == "assistant":
                    prompt_parts.append(f"\nAssistant: {content}")
        
        prompt_parts.append(f"\n\nUser Question: {user_message}")
        prompt_parts.append("\n\nAssistant:")
        
        full_prompt = "".join(prompt_parts)
        
        try:
            response = self.model.generate_content(full_prompt)
            return response.text
        except Exception as e:
            return f"Error generating response: {str(e)}"


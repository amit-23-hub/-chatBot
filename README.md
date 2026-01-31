# ML Interview Assistant Chatbot

An intelligent chatbot designed to help candidates prepare for machine learning interviews. Built with Gemini LLM, RAG (Retrieval Augmented Generation), FastAPI backend, and Streamlit frontend.

## Features

- 🤖 **AI-Powered Responses**: Uses Google's Gemini 2.5 Flash model for intelligent responses
- 📚 **RAG System**: Retrieval Augmented Generation for context-aware answers
- 💬 **Interactive Chat**: Clean Streamlit UI for seamless conversation
- 🎯 **ML-Focused**: Specialized knowledge base for ML interview topics
- 🔍 **Source Attribution**: Shows sources for each response

## Tech Stack

- **LLM**: Google Gemini 2.5 Flash
- **Backend**: FastAPI
- **Frontend**: Streamlit
- **Vector Database**: ChromaDB
- **Embeddings**: Sentence Transformers
- **RAG**: Custom implementation with semantic search

## Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd chatbotttt
```

2. **Create virtual environment (optional)**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**

Create a `.env` file in the root directory:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

Get your Gemini API key from: https://makersuite.google.com/app/apikey

## Usage

### Quick Start

**Terminal 1 - Backend:**
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Terminal 2 - Frontend:**
```bash
python -m streamlit run streamlit_app.py
```

### Using Batch Files (Windows)

**Terminal 1:**
```bash
run_backend.bat
```

**Terminal 2:**
```bash
run_frontend.bat
```

### Access Points

- **Frontend UI**: http://localhost:8501
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

### Initialize Knowledge Base

1. Open the Streamlit UI (http://localhost:8501)
2. Click "🔄 Initialize Knowledge Base" in the sidebar
3. Wait for confirmation
4. Start asking questions!

## API Endpoints

### `GET /`
Health check endpoint

### `GET /health`
Health status

### `POST /initialize`
Initialize the RAG system with documents

### `POST /chat`
Send a chat message

**Request:**
```json
{
  "message": "Explain gradient descent",
  "conversation_history": []
}
```

**Response:**
```json
{
  "response": "Gradient descent is...",
  "sources": ["Optimization", "ML Algorithms"]
}
```

## Project Structure

```
chatbotttt/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── gemini_client.py     # Gemini LLM integration
│   └── rag_system.py        # RAG implementation
├── streamlit_app.py         # Streamlit UI
├── requirements.txt         # Python dependencies
├── .env                     # Environment variables (create this)
├── run_backend.bat         # Windows backend starter
├── run_frontend.bat        # Windows frontend starter
├── chroma_db/              # Vector database (auto-generated)
└── README.md               # This file
```

## How It Works

1. **User asks a question** in the Streamlit UI
2. **RAG System** retrieves relevant documents from the knowledge base using semantic search
3. **Context is passed** to Gemini along with the user's question
4. **Gemini generates** a response using the context and conversation history
5. **Response is displayed** with source attribution

## Example Questions

- "What is machine learning?"
- "Explain gradient descent"
- "What is overfitting and how to prevent it?"
- "How does random forest work?"
- "What are evaluation metrics for classification?"
- "Explain bias-variance tradeoff"

## Troubleshooting

### Port Already in Use

If port 8000 or 8501 is already in use:

```bash
# Find process using port
netstat -ano | findstr ":8000"
netstat -ano | findstr ":8501"

# Kill the process (replace <PID> with actual process ID)
taskkill /PID <PID> /F

# Or kill all Python processes
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
```

### Streamlit Command Not Found

Use `python -m streamlit` instead of just `streamlit`:

```bash
python -m streamlit run streamlit_app.py
```

### API Connection Error

- Make sure FastAPI server is running on port 8000
- Check if the port is already in use
- Verify backend is accessible: http://localhost:8000/health

### Gemini API Error

- Verify your API key is correct in `.env`
- Check your API quota/limits
- Ensure the API key is valid and has permissions

### ChromaDB Issues

- Delete `chroma_db` folder and reinitialize
- Check file permissions
- The database will be recreated on initialization

### 500 Internal Server Error

- Check backend logs for detailed error messages
- Verify `.env` file has valid `GEMINI_API_KEY`
- Ensure RAG system is initialized (click "Initialize Knowledge Base" in UI)

## Customization

### Adding More Documents

Edit `app/rag_system.py` and add more documents to the `_load_sample_documents()` method, or implement PDF/document loading functionality.

### Modifying the Prompt

Edit the `system_prompt` in `app/gemini_client.py` to change the assistant's behavior.

### Changing the Model

Modify the model name in `app/gemini_client.py`:
```python
self.model = genai.GenerativeModel('gemini-2.5-flash')  # or gemini-2.5-pro, gemini-pro-latest
```

Available models: `gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-pro-latest`, `gemini-flash-latest`

## Future Enhancements

- [ ] PDF document upload and processing
- [ ] Multiple knowledge bases
- [ ] Conversation export
- [ ] Code syntax highlighting
- [ ] Performance metrics
- [ ] User authentication
- [ ] Multi-language support

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

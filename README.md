# FastAPI with LangChain Application

A FastAPI application integrated with LangChain and OpenAI for AI-powered chat functionality.

## Quick Start

### 1. Create and Activate Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate  # On macOS/Linux
# or on Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Environment Variables

Create a `.env` file in the project root:

```env
# OpenAI Configuration (Required)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-3.5-turbo

# LangSmith Tracing (Optional)
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=your_project_name

# Tavily Web Search (Optional)
TAVILY_API_KEY=your_tavily_api_key_here
```

### 4. Run the Application

**Make sure your virtual environment is activated first:**

```bash
source .venv/bin/activate
```

Choose one of the following methods:

#### Method 1: Using FastAPI Development Server (Recommended)
```bash
fastapi dev main.py
```

#### Method 2: Using Python directly
```bash
python main.py
```

Both methods will start the server on `http://localhost:8000`

## Environment Variables

### Required
- `OPENAI_API_KEY` - Your OpenAI API key

### Optional - OpenAI Configuration
- `OPENAI_MODEL` - OpenAI model to use (default: gpt-3.5-turbo)

### Optional - LangSmith Tracing
- `LANGSMITH_TRACING` - Enable LangSmith tracing (true/false, default: false)
- `LANGSMITH_ENDPOINT` - LangSmith API endpoint (default: https://api.smith.langchain.com)
- `LANGSMITH_API_KEY` - Your LangSmith API key for tracing
- `LANGSMITH_PROJECT` - LangSmith project name for organizing traces

### Optional - Tavily Web Search
- `TAVILY_API_KEY` - Your Tavily API key for web search functionality

## API Endpoints

- `GET /` - Serves the main HTML page
- `GET /health` - Health check and configuration status
- `POST /chat` - AI chat endpoint using LangChain
- `POST /search` - Web search endpoint using Tavily
- `GET /docs` - Interactive API documentation (available at `/docs`)

## Usage

1. Open your browser and navigate to `http://localhost:8000`
2. Use the web interface to interact with the AI chat
3. Visit `http://localhost:8000/docs` for interactive API documentation
4. Use `http://localhost:8000/health` to check application status

## Features

- **FastAPI Framework**: Modern, fast web framework for building APIs
- **LangChain Integration**: Advanced AI conversation capabilities with LangGraph support
- **OpenAI Integration**: Powered by OpenAI's language models
- **Tavily Web Search**: Real-time web search capabilities for AI applications
- **LangSmith Tracing**: Optional request tracing and monitoring for debugging and analytics
- **Interactive Documentation**: Auto-generated API docs with Swagger UI
- **Health Monitoring**: Built-in health check endpoint with configuration status
- **Static File Serving**: Support for CSS, JS, and other static assets

### LangSmith Benefits (when enabled)
- **Request Tracing**: Track all LangChain operations and API calls
- **Performance Monitoring**: Monitor response times and token usage
- **Debug Assistance**: Detailed logs for troubleshooting AI interactions
- **Analytics Dashboard**: View usage patterns and model performance

### Tavily Search Benefits (when enabled)
- **Real-time Web Search**: Get current information from the web
- **Structured Results**: Clean, formatted search results perfect for AI processing
- **Fast Performance**: Optimized for AI applications and LangChain integration
- **Reliable API**: Purpose-built for programmatic access

## Development

This project uses a Python virtual environment to isolate dependencies. Always ensure your virtual environment is activated before development:

```bash
source .venv/bin/activate
```

The application runs with FastAPI's built-in development server which includes:
- **Hot reload**: Automatically restarts on file changes when using `fastapi dev`
- **Debug mode**: Enhanced error messages and debugging capabilities  
- **Interactive docs**: Real-time API documentation
- **Validation**: Automatic request/response validation with Pydantic

### Virtual Environment Benefits
- **Isolated dependencies**: No conflicts with system or other project packages
- **Reproducible builds**: Exact package versions specified in requirements.txt
- **Clean development**: Easy to recreate the environment on different systems

## Troubleshooting

### Common Issues

1. **Virtual Environment Not Activated**: Make sure to run `source .venv/bin/activate` before running the application
2. **OpenAI API Key Error**: Make sure your `OPENAI_API_KEY` is set correctly in the `.env` file
3. **Port Already in Use**: If port 8000 is busy, the application will automatically find another available port
4. **Module Import Errors**: Ensure your virtual environment is activated and dependencies are installed with `pip install -r requirements.txt`

### Checking Application Status

Use the health endpoint to verify everything is working:
```bash
curl http://localhost:8000/health
```
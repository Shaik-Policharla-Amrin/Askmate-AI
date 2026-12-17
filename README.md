# 🤖 AskMate AI – LLM-Powered Intelligent Chatbot

An intelligent conversational AI assistant built using Python, Streamlit, and Google's Gemini API. AskMate AI combines conversational context, LLM-powered responses, and Python function calling to support learning, problem-solving, and everyday productivity tasks.

## ✨ Features

- **LLM-Powered Conversations:** Generates context-aware responses using Google's Gemini API.
- **Conversation Memory:** Maintains conversation history and uses previous messages to understand follow-up questions.
- **Multiple Chat Sessions:** Create and switch between separate conversations.
- **AI Function Calling:** Allows Gemini to identify when a Python tool should be executed.
- **Smart Calculator:** Performs mathematical calculations using a safe Python expression evaluator.
- **Word Counter:** Analyzes text and returns word and character counts.
- **AI Study Planner:** Generates structured, topic-specific study schedules.
- **Interactive UI:** ChatGPT-inspired interface with a sidebar, recent conversations, and a message composer.
- **Error Handling:** Handles API errors and invalid tool inputs.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application logic and tool execution |
| Google Gemini API | Large Language Model integration |
| Google Gen AI SDK | Model communication and function calling |
| Streamlit | Interactive chatbot interface |
| Python AST | Safe mathematical expression parsing |
| Python Session State | Conversation and session management |
| Git & GitHub | Version control |

## 🏗️ Architecture

```text
              USER
                |
                v
       Streamlit Chat Interface
                |
                v
       Conversation Management
                |
                v
          Gemini API
                |
         LLM Reasoning
                |
        Function Selection
                |
       +--------+---------+
       |        |         |
       v        v         v
   Calculator  Word     Study Plan
               Counter   Generator
       |        |         |
       +--------+---------+
                |
                v
       Tool Execution Results
                |
                v
         Gemini Response
                |
                v
          User Interface
```

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AskMate-AI.git
cd AskMate-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=your_available_gemini_model
```

Get an API key from [Google AI Studio](https://aistudio.google.com/apikey).

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 🔧 Available AI Tools

AskMate AI currently integrates three Python functions with Gemini:

**1. Calculator**

Accepts mathematical expressions and evaluates them using a restricted AST-based evaluator instead of executing arbitrary Python code.

**2. Word Counter**

Analyzes user-provided text and returns:
- Total word count
- Total character count

**3. Study Planner**

Generates a structured learning schedule based on:
- Selected topic
- Number of study days

Gemini can select an appropriate function based on the user's request. The application executes the function and returns its result to the model.

## 🧠 Key Concepts Demonstrated

- Large Language Model integration
- Prompt engineering and system instructions
- Conversational context management
- Gemini function calling
- Python tool execution
- Structured inputs and outputs
- API error handling
- Session-based application state

## 🔐 Security

- API credentials are stored in environment variables.
- `.env` and virtual environment directories are excluded through `.gitignore`.
- Mathematical expressions are parsed using Python AST rather than arbitrary code execution.

Never commit API keys or private credentials to GitHub.

## 🚀 Future Improvements

- Retrieval-Augmented Generation (RAG) for PDF-based question answering.
- Embeddings and vector database integration.
- Persistent conversation storage using SQLite.
- Multi-agent workflows using LangGraph.
- Evaluation of LLM responses for relevance and reliability.
- Response latency and token usage monitoring.
- User authentication and deployment rate limiting.

## 🎯 Project Objective

To explore practical applications of LLMs, conversational memory, and function calling by building an AI assistant that combines natural-language interaction with executable Python tools.

**Built as a hands-on project exploring applied AI and intelligent workflows.**

# Natural Language to SQL Assistant (using LangGraph & LangSmith)

A stateful database analytics agent built using **LangGraph** and **LangChain** that translates natural language prompts into SQLite queries, executes them against the `purestreak.db` database, and explains the query results back in natural language. All executions are tracked using **LangSmith** for full observability.

---

## Architecture Diagram

The agent operates as a stateful loop implemented with `StateGraph` and a custom state schema:

```mermaid
stateDiagram-v2
    [*] --> llm_call: START
    
    llm_call --> should_continue: Check LLM decision
    
    should_continue --> tool_node: If LLM generated tool calls (e.g. schema lookups, SELECT queries)
    should_continue --> [*]: If LLM generated final text response (END)
    
    tool_node --> llm_call: Feed tool output back to agent history
```

### Components:
1. **`llm_call` Node**: Decides the next step (whether to invoke a query tool or respond directly) based on instructions, schema information, and history.
2. **`should_continue` Router**: Inspects the last message for tool calls. If present, it routes to `tool_node`; otherwise, it terminates at `END`.
3. **`tool_node` Node**: Executes SQLite queries and schema lookups manually via mapped python tools.
4. **Tools**:
   - `get_db_schema`: Queries column metadata of tables `users` and `habits`.
   - `execute_sql_query`: Runs queries safely (restricts to `SELECT` only).

---

## Setup & Configuration

### Prerequisites
Make sure you have Python 3.9+ installed and run the following commands to install dependencies:
```bash
pip install langchain langchain-community langgraph python-dotenv typing-extensions requests
```

### Environment Configuration
Create a `.env` file in this directory (`/Users/faizan/AI/lang_to_sql/.env`) and add your API keys:
```env
# Gemini API Key
GOOGLE_API_KEY=your_gemini_api_key_here

# LangSmith Tracing Configuration
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key_here
```

---

## Usage

You can run queries in two ways:

### 1. Direct Command Line Query
Pass your natural language question as an argument:
```bash
python3 lang_to_sql.py "What is the habit streak of Gym for user Ali?"
```

### 2. Interactive CLI Mode
Run the script without arguments to enter the interactive shell:
```bash
python3 lang_to_sql.py
```
Outputs:
```text
--- LangGraph SQL Agent Interactive CLI ---
Ask any question about habits or users (e.g., 'What is Ali's habit streak?').
Type 'exit' or 'quit' to end.

SQL-Agent> 
```

import os
import sys
import sqlite3
import operator
from typing import Literal
from typing_extensions import TypedDict, Annotated
from dotenv import load_dotenv

from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

# Load environment variables (contains LangSmith and Gemini API keys)
load_dotenv()

# Verify environment
if not os.getenv("GOOGLE_API_KEY"):
    print("WARNING: GOOGLE_API_KEY not found in environment.")
if not os.getenv("LANGSMITH_API_KEY"):
    print("WARNING: LANGSMITH_API_KEY not found in environment. Tracing may not be enabled.")

# Initialize the Gemini model
llm = init_chat_model(
    "gemini-2.5-flash",
    model_provider="google_genai",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)

# Connect to the SQLite database
db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../purestreak.db"))

@tool
def get_db_schema() -> str:
    """Returns the schema of the SQLite database tables (users and habits). Use this to inspect the database structure."""
    try:
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        schema_info = []
        for table in ["users", "habits"]:
            c.execute(f"PRAGMA table_info({table});")
            columns = c.fetchall()
            col_desc = ", ".join([f"{col[1]} ({col[2]})" for col in columns])
            schema_info.append(f"Table '{table}' columns: {col_desc}")
        conn.close()
        return "\n".join(schema_info)
    except Exception as e:
        return f"Error retrieving schema: {str(e)}"

@tool
def execute_sql_query(sql_query: str) -> str:
    """Executes a SQLite SELECT query on purestreak.db and returns the results. Only SELECT queries are allowed."""
    # Safety Check: only allow SELECT queries
    cleaned_query = sql_query.strip().lower()
    if not cleaned_query.startswith("select"):
        return "Error: Only SELECT queries are permitted for safety reasons."
    try:
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute(sql_query)
        rows = c.fetchall()
        # Fetch column headers
        headers = [description[0] for description in c.description]
        conn.close()
        
        if not rows:
            return "No records found matching query."
            
        # Format as readable list
        result = [dict(zip(headers, row)) for row in rows]
        return str(result)
    except Exception as e:
        return f"Error executing query: {str(e)}"

# Define tools list and mapping
tools = [get_db_schema, execute_sql_query]
tools_by_name = {tool.name: tool for tool in tools}

# Augment the LLM with tools
model_with_tools = llm.bind_tools(tools)

# Define custom State schema
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

SYSTEM_PROMPT = """You are a helpful Data Analytics assistant for the PureStreak application.
The database has two tables: 'users' and 'habits'.

Your workflow:
1. If you don't know the schema of the tables, run get_db_schema first to get the columns.
2. Build a SQLite SELECT query to answer the user's question.
3. Run the query using execute_sql_query.
4. Translate the results back into a helpful response.

Rules:
- Be concise.
- Only run SELECT statements. If asked to update or delete, decline.
- Respond in plain text. Do not use markdown format.
"""

def llm_call(state: dict):
    """LLM decides whether to call a tool or not"""
    return {
        "messages": [
            model_with_tools.invoke(
                [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }

def tool_node(state: dict):
    """Performs the tool call manually"""
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""
    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END

# Build workflow StateGraph
agent_builder = StateGraph(MessagesState)

# Add nodes
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

# Add edges to connect nodes
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
agent_builder.add_edge("tool_node", "llm_call")

# Compile the agent
graph = agent_builder.compile()

def query_database(question: str):
    """Run a query using the LangGraph SQL assistant."""
    print(f"\nPrompt: {question}")
    initial_state = {"messages": [HumanMessage(content=question)], "llm_calls": 0}
    try:
        final_state = graph.invoke(initial_state)
        # Output conversation step details
        for m in final_state["messages"]:
            m.pretty_print()
        return final_state
    except Exception as e:
        print(f"Error during execution: {e}")
        return None

if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        query_database(query)
    else:
        print("--- LangGraph SQL Agent Interactive CLI ---")
        print("Ask any question about habits or users (e.g., 'What is Ali's habit streak?').")
        print("Type 'exit' or 'quit' to end.\n")
        while True:
            try:
                question = input("SQL-Agent> ")
                if question.strip().lower() in ["exit", "quit"]:
                    break
                if not question.strip():
                    continue
                query_database(question)
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")
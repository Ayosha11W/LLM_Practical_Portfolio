import sqlite3
import ast
import operator
from langchain_ollama import ChatOllama
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)
from langchain_core.tools import tool
from calendar_tools import (
    create_calendar_event,
    check_today_schedule
)

# 1. Connect to SQLite memory
conn = sqlite3.connect(
    "agent_memory.db",
    check_same_thread=False
)

# 2. Import the existing Lab 5 RAG function
from rag_pipeline import ask_question


# 3. Calculator Tool
@tool
def calculator(expression: str) -> str:
    """Perform mathematical calculations."""

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv
    }

    def calculate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](
                calculate(node.left),
                calculate(node.right)
            )

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -calculate(node.operand)
            if isinstance(node.op, ast.UAdd):
                return calculate(node.operand)

        raise ValueError("Unsupported mathematical expression")

    try:
        tree = ast.parse(expression, mode="eval")
        return str(calculate(tree.body))
    except Exception:
        return "Invalid mathematical expression."


# 4. Memory Search Tool
@tool
def memory_search(query: str) -> str:
    """Retrieve previously stored user information from SQLite."""

    words = query.lower().split()

    if not words:
        return "No relevant information found."

    conditions = " OR ".join(
        ["LOWER(information) LIKE ?" for word in words]
    )

    parameters = [f"%{word}%" for word in words]

    cursor = conn.execute(
        f"""
        SELECT information
        FROM memories
        WHERE {conditions}
        ORDER BY id DESC
        LIMIT 5
        """,
        parameters
    )

    results = cursor.fetchall()

    if results:
        return "\n".join(row[0] for row in results)

    return "No relevant information found in memory."


# 5. RAG Search Tool
@tool
def rag_search(question: str) -> str:
    """Retrieve relevant information from the university knowledge base."""

    try:
        answer = ask_question(question)
        return str(answer)

    except Exception as e:
        return f"RAG search error: {e}"


# 6. Register all three tools
tools = [
    calculator,
    memory_search,
    rag_search,
    create_calendar_event,
    check_today_schedule
]

tool_map = {
    "calculator": calculator,
    "memory_search": memory_search,
    "rag_search": rag_search,
    "create_calendar_event": create_calendar_event,
    "check_today_schedule": check_today_schedule
}


# 7. Initialize the LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)


# 8. System Message

# 8. System Message
# 8. System Message
messages = [
    SystemMessage(
        content="""You are a helpful university AI assistant.

You have access to five tools:

1. Calculator: Performs mathematical calculations.
2. Memory Search: Retrieves previously stored user information.
3. RAG Search: Retrieves information from university documents.
4. Create Calendar Event: Creates events in Google Calendar.
5. Check Today's Schedule: Retrieves today's Google Calendar events.

IMPORTANT CALENDAR RULES:

- When the user asks about today's schedule, today's events, or what they have planned today, ALWAYS call check_today_schedule.
- Do not ask whether the user wants to create an event when they ask to check their schedule.
- When the user asks to create an event, use create_calendar_event.
- Ask for missing event details before creating an event.
- Never claim an event was created unless the tool confirms success.

OTHER TOOL RULES:

- Use calculator for mathematical questions.
- Use memory_search for previously shared personal information.
- Use rag_search for university documents and academic questions.
- Never invent information.
- Respond in simple and understandable English.
"""
    )
]


def run_agent():

    print("RAG-Powered AI Agent is ready!")
    print("Type 'exit' to stop.\n")

    while True:

        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("AI Agent: Goodbye!")
            break

        messages.append(HumanMessage(content=user_input))

        response = llm_with_tools.invoke(messages)

        while response.tool_calls:

            messages.append(response)

            for tool_call in response.tool_calls:

                selected_tool = tool_map[tool_call["name"]]

                result = selected_tool.invoke(tool_call["args"])

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tool_call["id"]
                    )
                )

            response = llm_with_tools.invoke(messages)

        messages.append(response)

        print("AI Agent:", response.content)



if __name__ == "__main__":
    run_agent()

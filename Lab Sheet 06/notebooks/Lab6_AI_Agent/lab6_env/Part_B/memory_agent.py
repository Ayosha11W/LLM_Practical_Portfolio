import sqlite3
import re
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool


conn = sqlite3.connect("agent_memory.db", check_same_thread=False)

conn.execute("""
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    information TEXT,
    created_at TEXT
)
""")

conn.commit()


def save_memory(information):
    conn.execute(
        "INSERT INTO memories (information, created_at) VALUES (?, ?)",
        (information, datetime.now().isoformat())
    )
    conn.commit()


@tool
def calculator(expression: str) -> str:
    """Perform mathematical calculations."""

    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception:
        return "Invalid mathematical expression."


@tool
def memory_search(query: str) -> str:
    """Search SQLite memory for previously stored user information."""

    words = re.findall(r"[a-zA-Z0-9]+", query.lower())

    if not words:
        return "No relevant information found in memory."

    conditions = " OR ".join(
        ["LOWER(information) LIKE ?" for word in words]
    )

    parameters = [f"%{word}%" for word in words]

    cursor = conn.execute(
        f"SELECT information FROM memories WHERE {conditions} ORDER BY id DESC LIMIT 5",
        parameters
    )

    results = cursor.fetchall()

    if results:
        return "\n".join(item[0] for item in results)

    return "No relevant information found in memory."


tools = [calculator, memory_search]

tool_map = {
    "calculator": calculator,
    "memory_search": memory_search
}

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)

messages = [
    SystemMessage(
        content="""You are a helpful AI assistant.

You have access to two tools:
1. Calculator: Performs mathematical calculations.
2. Memory Search: Retrieves information stored in SQLite.

Use the memory_search tool whenever the user asks about
previously shared personal information.

If memory contains the user's name, respond naturally:
"Your name is Alex."

Do not repeat the database wording.
Never invent information that is not stored in memory."""
    )
]


def store_user_information(user_input):

    match = re.search(
        r"\bmy name is\s+([A-Za-z][A-Za-z\s'-]*)",
        user_input,
        re.IGNORECASE
    )

    if match:
        name = match.group(1).strip().rstrip(".,!?")
        save_memory(f"User's name is {name}.")
        return f"Nice to meet you, {name}!"

    return None


def run_agent():

    print("AI Agent with Memory is ready!")
    print("Type 'exit' to stop.\n")

    while True:

        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("AI Agent: Goodbye!")
            break

        stored_response = store_user_information(user_input)

        if stored_response:
            print("AI Agent:", stored_response)
            messages.append(HumanMessage(content=user_input))
            messages.append(
                HumanMessage(
                    content=f"Memory saved: {stored_response}"
                )
            )
            continue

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

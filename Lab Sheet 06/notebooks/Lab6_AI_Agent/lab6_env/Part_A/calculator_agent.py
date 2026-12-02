import ast
import operator
import time
import re

import os
import platform
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime
import psutil

import pyautogui
import pygetwindow as gw

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


operations = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod
}


def safe_calculate(expression):
    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value

        if isinstance(node, ast.BinOp):
            operation = operations.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operation")

            return operation(
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return evaluate(node.operand)

            if isinstance(node.op, ast.USub):
                return -evaluate(node.operand)

        raise ValueError("Invalid mathematical expression")

    tree = ast.parse(expression, mode="eval")
    return evaluate(tree)


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression using Windows Calculator."""

    result = safe_calculate(expression)

    pyautogui.hotkey("win", "r")
    time.sleep(1)

    pyautogui.write("calc")
    pyautogui.press("enter")

    time.sleep(2)

    windows = gw.getWindowsWithTitle("Calculator")

    if windows:
        windows[0].activate()
        time.sleep(0.5)

    pyautogui.write(expression, interval=0.1)
    pyautogui.press("enter")

    return f"Calculation: {expression} = {result}"

@tool
def get_date_time() -> str:
    """Get the current date and time."""

    current_time = datetime.now()

    return current_time.strftime("%Y-%m-%d %H:%M:%S")

@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and display user-provided text."""

    file_path = Path(tempfile.gettempdir()) / "ai_agent_notepad.txt"

    file_path.write_text(text, encoding="utf-8")

    subprocess.Popen(["notepad.exe", str(file_path)])

    return f"Notepad opened with the following text: {text}"

@tool
def search_files(directory: str, extension: str = "") -> str:
    """Search for files in a directory by extension."""

    folder = Path(directory)

    if not folder.exists() or not folder.is_dir():
        return "Directory does not exist."

    if extension and not extension.startswith("."):
        extension = "." + extension

    results = []

    for file in folder.rglob("*"):
        if file.is_file():
            if not extension or file.suffix.lower() == extension.lower():
                results.append(str(file))

    if not results:
        return "No matching files found."

    return "\n".join(results[:100])

@tool
def create_file(file_path: str, content: str) -> str:
    """Create a text file with the provided content."""

    path = Path(file_path)

    if path.suffix.lower() != ".txt":
        return "Please provide a .txt file path."

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(content, encoding="utf-8")

    return f"File successfully created: {path}"

@tool
def get_system_info() -> str:
    """Get operating system, processor and memory information."""

    os_name = platform.system()
    os_version = platform.version()
    processor = platform.processor()

    total_memory = psutil.virtual_memory().total / (1024 ** 3)
    available_memory = psutil.virtual_memory().available / (1024 ** 3)

    return f"""
    Operating System: {os_name}
    OS Version: {os_version}
    Processor: {processor}
    Total RAM: {total_memory:.2f} GB
    Available RAM: {available_memory:.2f} GB
    """


tools = [
    calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_file,
    get_system_info
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {
    tool.name: tool for tool in tools
}





def run_agent(user_input):

    messages = [
        SystemMessage(
    content="""
    You are an intelligent AI assistant with access to six tools.

    Available tools:

    1. calculator - Performs mathematical calculations.
    2. get_date_time - Retrieves the current date and time.
    3. open_notepad - Opens Windows Notepad and writes text.
    4. search_files - Searches for files in a specified directory.
    5. create_file - Creates text files with user-provided content.
    6. get_system_info - Retrieves computer specifications.

    Instructions:

    - Always use the appropriate tool when the user requests an action.
    - Use the calculator tool for mathematical calculations.
    - Use the date and time tool for date and time questions.
    - Use Notepad when the user asks to write text in Notepad.
    - Use file search when the user asks to find files.
    - Use file creation when the user asks to create a text file.
    - Use system information when the user asks about computer specifications.
    - Do not generate tool-call JSON as normal text.
    - Do not pretend that a tool has executed when it has not.
    - After executing a tool, explain the result clearly.
    """
),
        HumanMessage(content=user_input)
    ]

    for _ in range(5):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        if not response.tool_calls:

            # Fallback if the model generates JSON as text
            match = re.search(
                r"(?:calculate|what is|solve)\s+([0-9().+\-*/%\s]+)",
                user_input,
                re.IGNORECASE
            )

            if match:
                expression = match.group(1).strip()

                print("\nFallback: Calling calculator tool")

                result = calculator.invoke({
                    "expression": expression
                })

                print("Tool result:", result)

                print("\nAI Agent:", result)
                return

            print("\nAI Agent:", response.content)
            return

        for tool_call in response.tool_calls:

            selected_tool = tool_map[tool_call["name"]]

            print("\nTool selected:", tool_call["name"])
            print("Tool arguments:", tool_call["args"])

            result = selected_tool.invoke(tool_call["args"])

            print("Tool result:", result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )

    print("Agent reached its maximum execution steps.")


print("================================")
print("      CALCULATOR AI AGENT")
print("================================")

while True:

    user_input = input("\nYou: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    run_agent(user_input)

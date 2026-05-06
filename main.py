import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AnyMessage

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()


@tool
def add(a:float,b:float) ->float:
    """Add two numbers"""
    return a+b
    
def subtract(a: float, b: float) -> float:
    """subtract two numbers"""
    return a-b
    
@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


@tool
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    if b == 0:
        return "Error: Cannot divide by zero."
    return a / b

tools = [add, subtract, multiply, divide]

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)

def call_model(state: AgentState):
    """
    This node sends messages to the LLM.
    
    The llm can either:
    1. Return a final answer
    2. Return a tool call, like add(a=10, b=20)
    """
    print("*********** MESSAGE ***********",state["messages"])
    res = llm_with_tools.invoke(state["messages"])
    print("*********** RESULT ***********",res)
    return {"messages": [res]} 

def should_continue(state: AgentState):
    """
    Check the last LLM Response.
    
    if it contains the tool_calls got to the tool node.
    Otherwise, end the graph
    """
    
    last_message = state["messages"][-1]
    print("*********** last_message ***********",last_message)
    
    if last_message.tool_calls:
        return "tools"

    return END


tool_node = ToolNode(tools)

graph = StateGraph(AgentState)

graph.add_node("agent", call_model)
graph.add_node("tools", tool_node)

graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        END:END
    }
)

graph.add_edge("tools","agent")

app = graph.compile()

if __name__ == "__main__":
    result = app.invoke({
        "messages": [
            HumanMessage(content="What is 25 multiplied by 4 and then divide by 5 and then add 5 again and then substract 17 and provide the divided result")
        ]
    })

    for message in result["messages"]:
        print("\n---")
        print(type(message).__name__)
        print(message.content)
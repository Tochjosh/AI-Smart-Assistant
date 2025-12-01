import streamlit as st
from aiohttp.web_middlewares import middleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableSerializable, RunnableLambda
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from tools.tools import (
    open_app,
    web_search,
    file_tools,
    weather,
    get_current_time,
    wikidata,
    gmail_tool,
    retrieve_context
)
from config.agent_config import load_agent_config

MAIN_MODEL = st.secrets["llm"]["ollama_main_model"]


agent_context = load_agent_config()["ai_assistant"]

instructions = "\n".join(
    [
        agent_context["role"],
        agent_context["description"],
        ",".join(agent_context["goals"]),
        ",".join(agent_context["constraints"]),
    ]
)


tools = (
    file_tools
    + [open_app, web_search, weather, get_current_time, wikidata, retrieve_context]
    + gmail_tool
)

tool_node = ToolNode(tools)

chat_model = ChatOllama(
    model=MAIN_MODEL, validate_model_on_init=True, temperature=0.8
)


class AgentState(MessagesState):
    """State of the agent."""


def wrap_model(
    model: BaseChatModel,
) -> RunnableSerializable[AgentState, AIMessage]:
    model = chat_model.bind_tools(tools)
    preprocessor = RunnableLambda(
        lambda state: [SystemMessage(content=instructions)]
        + state["messages"],
        name="StateModifier",
    )
    return preprocessor | model


def should_continue(state: MessagesState):
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return END


def call_model(state: MessagesState):
    messages = state["messages"]
    response = chat_model.bind_tools(tools).invoke(messages)
    return {"messages": [response]}


workflow = StateGraph(MessagesState)

# Define the two nodes we will cycle between
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue, ["tools", END])
workflow.add_edge("tools", "agent")

agent = workflow.compile(checkpointer=MemorySaver())

import os

from dotenv import load_dotenv
import streamlit as st
from langchain_core.tools import tool
from langchain_community.tools import BraveSearch
from langchain_community.agent_toolkits import FileManagementToolkit
from langchain_community.utilities import OpenWeatherMapAPIWrapper
from langchain_google_community import GmailToolkit
from langchain_community.tools.wikidata.tool import (
    WikidataAPIWrapper,
    WikidataQueryRun,
)
from tools.tools_schema import OpenAppSchema
from database.vector_store import vector_store

load_dotenv()


# --- Tool: Open a macOS application ---
@tool("Open MacOS APP", args_schema=OpenAppSchema)
def open_app(app_name: str) -> str:
    """
    Opens an application on macOS using the 'open -a' command.
    """
    import subprocess

    try:
        subprocess.run(["open", "-a", app_name], check=True)
        return f"🟢 Opened {app_name}"
    except subprocess.CalledProcessError:
        return (
            f"❌ Failed to open '{app_name}'. Make sure the name is correct."
        )


# --- Tool: Document RAG  ---
@tool("Document RAG Tool", response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    try:
        retrieved_docs = vector_store.similarity_search(query, k=2)
        if not retrieved_docs:
            return "⚠️ No relevant documents found.", []

        serialized = "\n\n".join(
            f"Source: {doc.metadata}\nContent: {doc.page_content}"
            for doc in retrieved_docs
        )
        return serialized, retrieved_docs
    except Exception as e:
        return f"❌ Error retrieving context: {str(e)}", []


# --- Tool: Get Current Time ---
@tool("Get Current Date and Time")
def get_current_time() -> str:
    """
    Returns the current system time.
    """
    from datetime import datetime

    try:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        return f"❌ Unable to fetch system time: {str(e)}"


# --- Tool: Web search via BraveSearch ---
web_search = BraveSearch.from_api_key(
    api_key=st.secrets["api_keys"]["brave"],
    search_kwargs={"count": 3, "max_results": 5},
)

# --- Tool: Weather lookup ---
weather = OpenWeatherMapAPIWrapper().run

# --- Tool: File management ---
toolkit = FileManagementToolkit(root_dir=str(os.getcwd()))
file_tools = toolkit.get_tools()

# --- Tool: Wikidata ---
wikidata = WikidataQueryRun(api_wrapper=WikidataAPIWrapper())


# --- Tool: Gmail ---
gmail_tool = GmailToolkit().get_tools()


# --- Exported tools ---
__all__ = [
    "open_app",
    "web_search",
    "weather",
    "file_tools",
    "get_current_time",
    "wikidata",
    "gmail_tool",
    "retrieve_context",
]

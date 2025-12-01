import streamlit as st
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.agents.middleware import (
    wrap_model_call,
    ModelRequest,
    ModelResponse,
)
from typing import Callable


@wrap_tool_call
def handle_tool_errors(request, handler):
    """Handle tool execution errors with custom messages."""
    try:
        return handler(request)
    except Exception as e:
        # Return a custom error message to the model
        return ToolMessage(
            content=f"Tool error: Please check your input and try again. ({str(e)})",
            tool_call_id=request.tool_call["id"],
        )


@wrap_model_call
def inject_file_context(
    request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Inject context about files a user has uploaded this session."""
    # Read from State: get uploaded files metadata
    pass

    full_file_path = st.session_state.uploaded_file_path
    if not full_file_path:
        return handler(request)
    file_context = f"Current Selected Attached File Path is: {full_file_path}"
    # Inject file context before recent messages
    messages = [
        *request.messages,
        {"role": "user", "content": file_context},
    ]
    request = request.override(messages=messages)

    return handler(request)

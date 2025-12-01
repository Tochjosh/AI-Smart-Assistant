import time

import streamlit as st
from src.crew.crew import (
    conversation_manager_agent,
    extract_json_or_raise,
)
from src.components.sidebar import render_sidebar

st.markdown(
    """
    <style>
        section[data-testid="stSidebar"] {
            width: 400px !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("LiDAR Processor")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_las_file" not in st.session_state:
    st.session_state.selected_las_file = ""

render_sidebar()

for message in st.session_state.messages:
    st.chat_message(message["role"]).markdown(message["content"])


if prompt := st.chat_input("What is up?"):
    try:
        with st.status("🤖 Thinking", expanded=True) as status:
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append(
                {"role": "user", "content": prompt}
            )
            assistant_message_container = st.chat_message("assistant")
            message_placeholder = assistant_message_container.empty()
            full_response = ""

            # from src.crew.crew import run_assitant

            system_context = f"The path to the lidar file is: {st.session_state.selected_las_file}"
            full_response = conversation_manager_agent(prompt)

            response = ""
            for token in extract_json_or_raise(full_response.raw)["response"]:
                response += token
                message_placeholder.markdown(response + "▌")
                time.sleep(0.03)

            message_placeholder.markdown(response)
            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )
            status.update(
                label="✅ Assitant Response completed!",
                state="complete",
                expanded=True,
            )
    except Exception as e:
        raise e
        st.session_state.messages.pop()
        st.error(f"An error occurred: {e}")
        st.stop()

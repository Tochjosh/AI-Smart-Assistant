import streamlit as st

def initialize_states():
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None

    if "threads" not in st.session_state:
        st.session_state.threads = []

    if "thread_offset" not in st.session_state:
        st.session_state.thread_offset = 0

    if "clear_chat" not in st.session_state:
        st.session_state.clear_chat = False
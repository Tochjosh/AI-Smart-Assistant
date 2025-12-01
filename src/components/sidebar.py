import uuid

import streamlit as st
from tools.rag.embedding import embed_document

THREADS_PER_PAGE = 10  # number of threads per page


def on_select_thread():
    st.session_state.thread_id = st.session_state.selected_thread_id
    st.session_state.clear_chat = False


def attach_file_component():
    """Component to handle file attachment and saving."""
    uploaded_file = st.sidebar.file_uploader(
        "📎 Attach a document",
        type=["pdf", "txt", "docx", "doc", "csv", "xlsx", "xls", "md"],
    )

    if uploaded_file:
        try:
            import os

            root_dir = os.getcwd()
            docs_dir = os.path.join(root_dir, "documents")
            os.makedirs(docs_dir, exist_ok=True)

            file_path = os.path.join(docs_dir, uploaded_file.name)
            embed_document(file_path)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.session_state.uploaded_file_path = file_path
            st.success(f"✅ File saved to {file_path}")
        except Exception as e:
            raise e
            st.error(f"❌ Failed to save file: {e}")


def render_start_chat_button():
    if st.sidebar.button("Start A New Thread"):
        # Generate new thread id
        st.session_state.thread_id = uuid.uuid4()
        # Clear current messages for UI
        st.session_state.messages = []
        st.session_state.clear_chat = True
        st.session_state.thread_offset = 0
        st.session_state.selected_thread_id = None
        st.rerun()


def render_thread_list(memory):

    # Fetch threads for the current page
    threads = memory.load_threads(
        offset=st.session_state.thread_offset, limit=THREADS_PER_PAGE
    )

    if threads:
        st.session_state.threads = threads
        # Map id -> title for display
        id_to_title = {t["id"]: t["title"] for t in threads}

        # Radio list for thread selection
        selected_thread_id = st.sidebar.radio(
            "Select A Thread",
            options=list(id_to_title.keys()),
            format_func=lambda id: id_to_title[id],
            index=None,
            key="selected_thread_id",
            on_change=on_select_thread,
        )

        if selected_thread_id:
            st.session_state.thread_id = selected_thread_id
            st.session_state.messages = memory.load_thread_messages(
                uuid.UUID(selected_thread_id)
            )
    else:
        st.sidebar.write("No Chats Yet.")

    return threads if threads else []


def render_delete_thread_button(memory):
    if st.sidebar.button("🗑 Delete Selected Thread"):
        if st.session_state.thread_id:
            memory.delete_thread(st.session_state.thread_id)
            st.session_state.thread_id = None
            st.session_state.messages = []
            st.rerun()


def render_pagination(threads):
    # Align Previous and Next buttons side by side
    col1, col2 = st.sidebar.columns([1, 1])
    if (
        col1.button("Prev")
        and st.session_state.thread_offset >= THREADS_PER_PAGE
    ):
        st.session_state.thread_offset -= THREADS_PER_PAGE
        st.rerun()
    if col2.button("Next") and len(threads) == THREADS_PER_PAGE:
        st.session_state.thread_offset += THREADS_PER_PAGE
        st.rerun()


def render_sidebar(memory):
    st.sidebar.markdown(
        """
        <style>
        .sidebar-section {
            border: 1px solid #ddd;
            padding: 8px 12px;
            margin-bottom: 8px;
            border-radius: 6px;
            background-color: #fafafa;
        }
        .sidebar-section h3 {
            margin-top: 0;
            margin-bottom: 6px;
            font-weight: 600;
            font-size: 1.1em;
        }
        /* Limit height of thread list section and make it scrollable if needed */
        #thread-list-container {
            max-height: 250px;
            overflow-y: auto;
            padding-right: 6px; /* space for scrollbar */
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    render_start_chat_button()
    st.sidebar.markdown("</div>", unsafe_allow_html=True)

    st.sidebar.markdown(
        '<div class="sidebar-section" id="thread-list-container">',
        unsafe_allow_html=True,
    )
    st.sidebar.title("Your Chat Threads")
    threads = render_thread_list(memory)
    render_pagination(threads)
    st.sidebar.markdown("</div>", unsafe_allow_html=True)

    render_delete_thread_button(memory)

    st.sidebar.markdown(
        '<div class="sidebar-section">', unsafe_allow_html=True
    )
    st.sidebar.markdown("### Attach File")
    attach_file_component()

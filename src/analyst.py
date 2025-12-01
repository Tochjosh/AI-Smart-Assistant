from langchain.agents.agent_types import AgentType
from langchain_bodo import create_bodo_dataframes_agent
from agents import chat_model, tool_node

analyst = chat_model.bind_tools(tools=tool_node)


def handle_new_prompt(prompt: str):
    """Process a new user prompt and stream assistant response."""
    agent = agent
    st.session_state.clear_chat = False
    st.chat_message("user").markdown(prompt)

    assistant_container = st.chat_message("assistant")
    response_placeholder = assistant_container.empty()

    messages = [{"role": "user", "content": prompt}]
    if st.session_state.thread_id is None:
        st.session_state.thread_id = uuid.uuid4()

    response = ""
    if st.session_state.uploaded_dataset_path is not None:
        # Read the file into a DataFrame
        if st.session_state.uploaded_dataset_path.endswith((".csv", ".tsv")):
            sep = "\t" if st.session_state.uploaded_dataset_path.endswith(".tsv") else ","
            df = pd.read_csv(st.session_state.uploaded_dataset_path, sep=sep)
        else:  # Excel
            df = pd.read_excel(st.session_state.uploaded_dataset_path)

        agent = create_bodo_dataframes_agent(
            analyst, df, verbose=True, allow_dangerous_code=True
        )

    for chunk in agent.stream(
        {"messages": messages},
        stream_mode="messages",
        config={"thread_id": st.session_state.thread_id},
    ):
        if isinstance(chunk[0], AIMessageChunk) and hasattr(
            chunk[0], "content"
        ):
            response += getattr(chunk[0], "content")
            response_placeholder.markdown(response)
        time.sleep(0.01)

    if response:
        response_placeholder.markdown(response)
        memory.save_context(prompt, response, st.session_state.thread_id)

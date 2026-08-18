import streamlit as st

from rag_backend import ask_college_assistant

st.set_page_config(
    page_title="College Knowledge Assistant",
    page_icon="🎓",
)

st.title("College Policy and Placement Assistant")
st.caption("Answers are grounded in indexed college documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about college policies")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching approved documents..."):
            result = ask_college_assistant(question)

        st.markdown(result["answer"])

        if result["citations"]:
            st.markdown("**Sources**")
            for citation in result["citations"]:
                page = citation["page"]
                page_text = (
                    f" · page {page + 1}"
                    if isinstance(page, int)
                    else ""
                )
                with st.expander(
                    f"{citation['source']}{page_text}"
                ):
                    st.write(citation["excerpt"])

        if not result["supported"]:
            st.warning("The indexed documents did not support this answer.")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
    })
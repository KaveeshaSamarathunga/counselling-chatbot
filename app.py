"""Student-facing interface. Run with: streamlit run app.py"""
import streamlit as st
import config
import rag

st.set_page_config(page_title="Student Support Chatbot", page_icon="🎓")
st.title("Student Support Chatbot")
st.caption("Preliminary information only. This is not a counsellor and cannot diagnose. Please don't share names or "
           "ID numbers. Chats stay on this computer and are cleared when you close the page.")

with st.sidebar:
    st.header("Settings")
    use_ontology = st.toggle("Use ontology", value=True, help="Turn off to compare with ordinary RAG")
    show_trace = st.toggle("Show how the answer was made", value=False)
    st.write(f"Local model: `{config.CHAT_MODEL}`")
    st.write(f"Embeddings: `{config.EMBED_MODEL}`")
    if st.button("Clear chat"):
        st.session_state.clear()


def show(result, trace):
    st.markdown(result["answer"])
    if result["sources"]:
        st.markdown("**Sources**\n" + "\n".join(f"- {s}" for s in result["sources"]))
    if result["referrals"] and result["action"] != "crisis":
        st.info("People who can help: " + "; ".join(f"**{t}** - {d}" for t, d in result["referrals"]))
    if trace:
        with st.expander("How this answer was made", expanded=True):
            f = result["facts"]
            st.markdown(f"**1. Ontology** - concerns: {', '.join(f['concerns']) or 'none'}; "
                        f"related: {', '.join(f['related']) or 'none'}; risk found by: {result['risk_found_by'] or 'none'}")
            st.markdown(f"**2. Search text** - {result['expanded']}")
            st.markdown("**3. Retrieved passages**")
            for i, p in enumerate(result["passages"], 1):
                st.markdown(f"`S{i}` {p['meta']['file']} chunk {p['meta']['chunk']} - similarity "
                            f"{p['similarity']:.3f}, final score {p['score']:.3f}")
                st.caption(p["text"][:220] + "...")
            st.markdown(f"**4. Action** - {result['action']}")
            if result["prompt"]:
                st.markdown("**5. Prompt sent to Ollama**")
                st.code(result["prompt"], language=None, wrap_lines=True)


chat = st.session_state.setdefault("chat", [])
for turn in chat:
    st.chat_message("user").write(turn["query"])
    with st.chat_message("assistant"):
        show(turn, show_trace)

if question := st.chat_input("How can I help?"):
    st.chat_message("user").write(question)
    history = [chat[-1]["query"]] if chat and chat[-1]["action"] == "clarify" else []
    with st.chat_message("assistant"), st.spinner("Looking through the guidance..."):
        try:
            turn = {**rag.answer(question, use_ontology, history), "query": question}
        except Exception as error:
            st.error(f"Something went wrong. Is Ollama running, and have you run ingest.py? Details: {error}")
            st.stop()
        show(turn, show_trace)
    chat.append(turn)

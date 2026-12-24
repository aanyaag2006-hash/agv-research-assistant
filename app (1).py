import os
import streamlit as st

st.set_page_config(
    page_title="AGV Research Assistant",
    page_icon="🤖",
    layout="wide"
)

if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

if not os.environ.get("GROQ_API_KEY"):
    st.error("Please configure your Groq API key in Streamlit Secrets.")
    st.stop()

import agv_rag

st.title("🤖 AGV Research Assistant")
st.caption("AI-powered engineering research with source-grounded answers.")

query = st.text_input(
    "Ask an engineering question",
    placeholder="How does an AGV turn?"
)

if st.button("Ask", type="primary"):
    if query.strip():
        with st.spinner("Retrieving sources and researching..."):
            result = agv_rag.ask_agv(query)

        st.subheader("Answer")
        st.markdown(result["final_answer"])

        with st.expander("Fact-check report"):
            st.markdown(result["audit"])

        with st.expander("Retrieved sources"):
            for source in result["sources"]:
                st.markdown(
                    f"**{source['source_id']} — {source['title']}**"
                )
                st.write(source["text"])
                st.markdown(f"[Open source]({source['url']})")
                st.divider()

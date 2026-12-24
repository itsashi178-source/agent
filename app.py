"""Streamlit user interface. Run by Streamlit Cloud."""
import os

# Turn off CrewAI telemetry and tracing (must be set before importing CrewAI)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

import streamlit as st

from agent import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.write("Enter a topic and the agent will search the web and write a report.")

try:
    api_key = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("Add GROQ_API_KEY in your app's Settings → Secrets.")
    st.stop()

topic = st.text_input("Research topic", placeholder="e.g. AI in healthcare")

if st.button("Generate report", type="primary"):
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        try:
            with st.spinner("Researching… this can take a minute or two."):
                st.session_state.report = run_research(topic.strip(), api_key)
        except Exception as error:
            st.session_state.pop("report", None)
            if "rate" in str(error).lower() and "limit" in str(error).lower():
                st.error("Groq's free limit was reached. Wait a minute and try again.")
            else:
                st.error(f"Something went wrong: {error}")

# Stored in session_state so the report stays after clicking Download
if "report" in st.session_state:
    st.markdown(st.session_state.report)
    st.download_button(
        "Download report",
        data=st.session_state.report,
        file_name="research_report.md",
        mime="text/markdown",
    )

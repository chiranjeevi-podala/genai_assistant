import streamlit as st
from transformers import pipeline
from langchain_core.documents import Document

from utils import create_vector_store, search

st.set_page_config(page_title="AI Career Assistant")
st.title("🔍 AI Career Assistant (FREE, NO API KEY)")

# -----------------------
# Knowledge Base
# -----------------------
docs = [
    Document(page_content="DevOps uses Docker, Kubernetes, CI/CD, AWS."),
    Document(page_content="Cybersecurity includes ethical hacking, network security."),
    Document(page_content="Data Science uses Python, ML, statistics, visualization."),
    Document(page_content="Full Stack includes React, Node.js, databases."),
]

# -----------------------
# Vector DB
# -----------------------
index, texts = create_vector_store(docs)

# -----------------------
# FIXED MODEL (IMPORTANT)
# -----------------------
llm = pipeline(
    "text-generation",
    model="google/flan-t5-base"
)

# -----------------------
# User Input
# -----------------------
query = st.text_input("Ask your career question:")

# -----------------------
# Response
# -----------------------
if query:
    results = search(query, index, texts)
    context = "\n".join(results)

    prompt = f"""
You are a helpful career advisor.

Context:
{context}

Question:
{query}

Give a simple, clear answer for students.
"""

    response = llm(prompt, max_new_tokens=200)

    st.subheader("💡 Answer")
    st.write(response[0]["generated_text"])
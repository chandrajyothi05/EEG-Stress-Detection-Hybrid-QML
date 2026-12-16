import streamlit as st

from demo.ui import content


def render() -> None:
    st.title("Explainability and model outputs")
    for item in content.EXPLAINABILITY:
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

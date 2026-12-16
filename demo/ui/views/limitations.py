import streamlit as st

from demo.ui import content


def render() -> None:
    st.title("Limitations")
    for item in content.LIMITATIONS:
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

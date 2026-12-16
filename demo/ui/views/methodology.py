import streamlit as st

from demo.ui import content


def render() -> None:
    st.title("Methodology")
    for item in content.METHODOLOGY:
        st.subheader(item["heading"])
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

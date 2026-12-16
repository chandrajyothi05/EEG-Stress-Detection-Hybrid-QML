import streamlit as st

from demo.ui import content


def render() -> None:
    st.title("Overview")
    lead = content.OVERVIEW[0]
    st.info(lead["text"])
    st.caption(f"Source: {lead['source']}")
    for item in content.OVERVIEW[1:]:
        st.subheader(item["heading"])
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

import streamlit as st

from demo.ui import content


def render() -> None:
    st.title("Datasets")
    st.dataframe(
        [
            {
                "Dataset": item["dataset"],
                "Total subjects": item["total_subjects"],
                "Training": item["training_subjects"],
                "Validation": item["validation_subjects"],
                "Test": item["test_subjects"],
                "Configured EEG channels": item["configured_channels"],
                "Configured sampling rate (Hz)": item["configured_sampling_rate_hz"],
                "Labels": item["label_mapping"],
                "Source": item["source"],
            }
            for item in content.DATASET_FACTS
        ],
        hide_index=True,
        use_container_width=True,
    )
    for item in content.DATASET_FACTS:
        st.caption(f"{item['dataset']} note: {item['note']} Source: {item['source']}")
    st.subheader("Shared preprocessing")
    for item in content.DATASET_METHODS:
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

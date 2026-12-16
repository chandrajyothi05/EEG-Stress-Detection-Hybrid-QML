import streamlit as st

from demo.ui import content


def render() -> None:
    st.title("Saved research results")
    notes = {item["key"]: item for item in content.RESULT_NOTES}
    st.warning(notes["disclaimer"]["text"])
    st.caption(f"Source: {notes['disclaimer']['source']}")

    st.subheader("Primary: seed-42 nested subject-CV")
    st.caption(notes["oof"]["text"])
    st.caption(f"Source: {notes['oof']['source']}")
    st.dataframe(
        [
            {
                "Dataset": row["dataset"],
                "Model": row["model"],
                "Subjects": row["subjects"],
                "Subject-condition records": row["subject_condition_records"],
                "Accuracy": row["accuracy"],
                "Accuracy 95% CI": row["accuracy_ci_95"],
                "Precision": row["precision"],
                "Recall": row["recall"],
                "F1": row["f1"],
                "Source": row["source"],
            }
            for row in content.OOF_RESULTS
        ],
        hide_index=True,
        use_container_width=True,
    )

    columns = st.columns(2)
    for column, dataset in zip(columns, ("STEW", "EEGMAT")):
        rows = [row for row in content.OOF_RESULTS if row["dataset"] == dataset]
        with column:
            st.markdown(f"**{dataset} OOF accuracy**")
            st.bar_chart(
                {row["model"]: row["accuracy"] for row in rows},
                use_container_width=True,
            )
            st.caption(
                "Source: "
                + "; ".join(sorted({row["source"] for row in rows}))
            )

    with st.expander("Secondary score-ranking metrics"):
        st.write(notes["score"]["text"])
        st.caption(f"Source: {notes['score']['source']}")
        st.dataframe(
            [
                {
                    "Dataset": row["dataset"],
                    "Model": row["model"],
                    "ROC-AUC (95% CI)": row["roc_auc_95_ci"],
                    "PR-AUC (95% CI)": row["pr_auc_95_ci"],
                    "Within-subject AUC (95% CI)": row["within_subject_auc_95_ci"],
                    "Source": row["source"],
                }
                for row in content.OOF_SCORE_RESULTS
            ],
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Classical Welch band-power baselines")
    st.dataframe(
        [
            {
                "Dataset": row["dataset"],
                "Model": row["model"],
                "Accuracy": row["accuracy"],
                "Accuracy 95% CI": row["accuracy_ci_95"],
                "Balanced accuracy": row["balanced_accuracy"],
                "Precision": row["precision"],
                "Recall": row["recall"],
                "F1": row["f1"],
                "Source": row["source"],
            }
            for row in content.WELCH_RESULTS
        ],
        hide_index=True,
        use_container_width=True,
    )
    for item in content.WELCH_COMPARISON_SUMMARY:
        st.info(item["text"])
        st.caption(f"Source: {item['source']}")

    st.subheader("Paired architecture comparisons")
    st.write(notes["paired"]["text"])
    st.caption(f"Source: {notes['paired']['source']}")
    st.dataframe(
        [
            {
                "Dataset": row["dataset"],
                "Comparison": row["comparison"],
                "Mean accuracy difference": row["mean_accuracy_difference"],
                "Paired bootstrap 95% CI": row["ci_95"],
                "Wins / losses / ties": row["wins_losses_ties"],
                "Exact sign p": row["sign_test_p"],
                "Holm-adjusted p": row["holm_adjusted_p"],
                "Cohen's dz": row["cohens_dz"],
                "Source": row["source"],
            }
            for row in content.PAIRED_ARCHITECTURE_RESULTS
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Pooled VQC versus MLP")
    for item in content.POOLED_HEAD_RESULT:
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

    st.subheader("Recording-order diagnostics")
    for item in content.RECORDING_ORDER_RESULTS:
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

    with st.expander("Historical fixed-partition evaluation"):
        st.write(notes["historical"]["text"])
        st.caption(f"Source: {notes['historical']['source']}")


    st.warning(
        "Accuracy, precision, recall, F1-score, and confusion matrix are not hard-coded here. "
        "They should be displayed from actual test-set evaluation results saved during model training. "
        "The previous app showed 100% accuracy, but the evaluation output was not included in the supplied app.py."
    )

# =========================================================
# DEVELOPER PAGE
# =========================================================
elif page == "👨‍💻 Developer":
    show_hero("👨‍💻 Developer", "Information about the developer and project resources.")

    col1, col2 = st.columns([1, 2.5])
    with col1:
        photo = BASE_DIR / "prasad.jpeg"
        if photo.exists():
            st.image(str(photo), use_container_width=True)
        else:
            st.info("Add prasad.jpeg to the app folder to display the developer photo.")

    with col2:
        st.title("Durga Prasad Annamdevula")
        st.write("🎓 BCA Graduate")
        st.write("💻 Machine Learning | Python | Data Science")
        st.write("📧 durgaprasadannamdevula41@gmail.com")
        st.write("🌐 Customer Churn Prediction Project")
        st.markdown(
            "🔗 [GitHub – Customer Churn Prediction Project]"
            "(https://github.com/Annamdevula1/Customer-Churn-Prediction-Project)"
        )
        st.markdown(
            "🔗 [LinkedIn – Developer Profile]"
            "(https://www.linkedin.com/in/durga-prasad-annamdevula-232538341)"
        )

    st.divider()
    st.caption("Customer Churn Prediction System · Developed using Streamlit and Machine Learning.")
    st.caption("© 2026 Durga Prasad Annamdevula")

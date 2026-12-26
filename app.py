
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# LOAD MODEL AND LABEL ENCODERS
# ==========================================
@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "customer_churn_model.pkl")
    label_encoders = joblib.load(BASE_DIR / "label_encoders.pkl")
    return model, label_encoders


try:
    model, label_encoders = load_model()
    model_error = None

except Exception as e:
    model = None
    label_encoders = {}
    model_error = str(e)


# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>

.stApp {
    background-color: var(--background-color);
    color: var(--text-color);
}

.header-box {
    background: linear-gradient(90deg, #123B78, #1687D9);
    border-radius: 18px;
    padding: 25px;
    margin-bottom: 22px;
}

.hero-title {
    font-size: 36px;
    font-weight: bold;
    color: white;
    text-align: center;
}

.hero-subtitle {
    font-size: 17px;
    color: white;
    text-align: center;
    margin-top: 10px;
}

.section-title {
    font-size: 27px;
    font-weight: bold;
    color: var(--text-color);
}

[data-testid="stMetric"] {
    background-color: var(--secondary-background-color);
    border-radius: 14px;
    padding: 15px;
    border: 1px solid rgba(128,128,128,0.3);
}

.stButton > button,
.stFormSubmitButton > button {
    background: #1565C0;
    color: white;
    border-radius: 10px;
    min-height: 48px;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #0D47A1;
    color: white;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,128,128,0.25);
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER FUNCTION
# ==========================================
def show_header(title, subtitle):

    st.markdown(f"""
    <div class="header-box">

        <div class="hero-title">
            {title}
        </div>

        <div class="hero-subtitle">
            {subtitle}
        </div>

    </div>
    """, unsafe_allow_html=True)


# ==========================================
# PREDICTION FUNCTION
# ==========================================
def generate_prediction(customer):

    if model is None:
        raise RuntimeError("Machine learning model is not loaded.")

    customer = customer.copy()

    categorical_columns = [
        "Gender",
        "Married",
        "Offer",
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Internet Type",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Unlimited Data",
        "Contract",
        "Paperless Billing",
        "Payment Method"
    ]

    for column in categorical_columns:

        customer[column] = label_encoders[column].transform(
            [customer[column]]
        )[0]

    input_data = pd.DataFrame([customer])

    if hasattr(model, "feature_names_in_"):

        input_data = input_data.reindex(
            columns=model.feature_names_in_,
            fill_value=0
        )

    prediction = model.predict(input_data)[0]

    probability = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        # Only retain Stay and Churn probabilities.
        # Class 0 = Stay, Class 1 = Churn.
        classes = list(model.classes_)

        probability = {}

        for class_value, prob in zip(classes, probabilities):

            if class_value == 0:
                probability["Stay"] = float(prob)

            elif class_value == 1:
                probability["Churn"] = float(prob)

    return prediction, probability


# ==========================================
# SIDEBAR CLICKABLE NAVIGATION
# ==========================================
st.sidebar.title("📋 Navigation")

st.sidebar.caption("Select a section to continue")

page = st.sidebar.radio(
    "Navigation Menu",
    [
        "🏠 Home",
        "👤 Customer Form",
        "📊 Prediction",
        "📈 Data Visualizations",
        "📌 Project Information",
        "🤖 Model Information",
        "👨‍💻 Developer"
    ],
    label_visibility="collapsed",
    key="navigation"
)

st.sidebar.divider()

st.sidebar.info("""
**Customer Churn Prediction**

Random Forest Classifier

Machine Learning Project
""")

st.sidebar.markdown("---")

st.sidebar.caption(
    "© 2026 Customer Churn Prediction System"
)


# ==========================================
# HOME PAGE
# ==========================================
if page == "🏠 Home":

    show_header(
        "📊 Customer Churn Prediction System",
        "Predict whether a telecom customer is likely to Stay or Churn using Random Forest Machine Learning."
    )

    image_path = BASE_DIR / "project image.jpeg"

    if image_path.exists():
        st.image(
            str(image_path),
            use_container_width=True
        )

    st.markdown("## 📌 Project Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📂 Dataset Records", "7,043")

    with col2:
        st.metric("📈 Features", "38")

    with col3:
        st.metric("🤖 Algorithm", "Random Forest")

    with col4:
        st.metric("🎯 Accuracy", "100%")

    st.divider()

    st.markdown("## 📝 About the Project")

    st.write("""
    The Customer Churn Prediction System uses machine learning
    to predict whether a telecom customer is likely to continue
    using services or leave the company.

    It analyzes customer information, service usage, contract
    details and billing information to generate predictions.
    """)

    st.markdown("## ⚙️ Project Workflow")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            "**1. Customer Details**\n\nEnter customer information."
        )

    with col2:
        st.info(
            "**2. Machine Learning**\n\nRandom Forest processes the input."
        )

    with col3:
        st.success(
            "**3. Prediction**\n\nView the predicted customer status."
        )

    st.divider()

    st.markdown("## 🚀 Get Started")

    st.write("""
    Use the clickable navigation menu on the left to explore
    Customer Form, Prediction, Data Visualizations and other
    project sections.
    """)


# ==========================================
# CUSTOMER FORM PAGE
# ==========================================
elif page == "👤 Customer Form":

    show_header(
        "👤 Customer Information Form",
        "Enter customer details to predict customer churn."
    )

    st.markdown("## 📝 Customer Information")

    with st.form("customer_form"):

        # --------------------------------------
        # PERSONAL INFORMATION
        # --------------------------------------
        st.subheader("👤 Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            married = st.selectbox(
                "Married",
                ["Yes", "No"]
            )

            dependents = st.number_input(
                "Number of Dependents",
                min_value=0,
                max_value=10,
                value=0
            )

        with col2:

            number_referrals = st.number_input(
                "Number of Referrals",
                min_value=0,
                max_value=20,
                value=0
            )

            tenure = st.number_input(
                "Tenure in Months",
                min_value=0,
                max_value=100,
                value=12
            )

            offer = st.selectbox(
                "Offer",
                [
                    "Offer A",
                    "Offer B",
                    "Offer C",
                    "Offer D",
                    "Offer E"
                ]
            )

        st.divider()

        # --------------------------------------
        # SERVICE DETAILS
        # --------------------------------------
        st.subheader("📞 Service Details")

        col3, col4 = st.columns(2)

        with col3:

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            avg_long_distance = st.number_input(
                "Average Monthly Long Distance Charges",
                min_value=0.0,
                value=20.0
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["Yes", "No"]
            )

            internet_type = st.selectbox(
                "Internet Type",
                [
                    "DSL",
                    "Fiber Optic",
                    "Cable",
                    "None"
                ]
            )

        with col4:

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No"]
            )

            device_protection = st.selectbox(
                "Device Protection Plan",
                ["Yes", "No"]
            )

            premium_support = st.selectbox(
                "Premium Tech Support",
                ["Yes", "No"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No"]
            )

            unlimited_data = st.selectbox(
                "Unlimited Data",
                ["Yes", "No"]
            )

        st.divider()

        # --------------------------------------
        # BILLING INFORMATION
        # --------------------------------------
        st.subheader("💳 Billing Information")

        col5, col6 = st.columns(2)

        with col5:

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-Month",
                    "One Year",
                    "Two Year"
                ]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Bank Withdrawal",
                    "Credit Card",
                    "Mailed Check"
                ]
            )

            monthly_charge = st.number_input(
                "Monthly Charge",
                min_value=0.0,
                value=70.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=1000.0
            )

        with col6:

            total_refunds = st.number_input(
                "Total Refunds",
                min_value=0.0,
                value=0.0
            )

            total_extra_data = st.number_input(
                "Total Extra Data Charges",
                min_value=0.0,
                value=0.0
            )

            total_long_distance = st.number_input(
                "Total Long Distance Charges",
                min_value=0.0,
                value=200.0
            )

            total_revenue = st.number_input(
                "Total Revenue",
                min_value=0.0,
                value=1200.0
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Predict Customer Status",
            use_container_width=True
        )

    # --------------------------------------
    # SAVE DETAILS AND PREDICT ON SAME PAGE
    # --------------------------------------
    if submitted:

        customer_data = {

            "Gender": gender,
            "Age": age,
            "Married": married,
            "Number of Dependents": dependents,
            "Number of Referrals": number_referrals,
            "Tenure in Months": tenure,
            "Offer": offer,
            "Phone Service": phone_service,
            "Avg Monthly Long Distance Charges": avg_long_distance,
            "Multiple Lines": multiple_lines,
            "Internet Service": internet_service,
            "Internet Type": internet_type,
            "Online Security": online_security,
            "Online Backup": online_backup,
            "Device Protection Plan": device_protection,
            "Premium Tech Support": premium_support,
            "Streaming TV": streaming_tv,
            "Streaming Movies": streaming_movies,
            "Unlimited Data": unlimited_data,
            "Contract": contract,
            "Paperless Billing": paperless,
            "Payment Method": payment_method,
            "Monthly Charge": monthly_charge,
            "Total Charges": total_charges,
            "Total Refunds": total_refunds,
            "Total Extra Data Charges": total_extra_data,
            "Total Long Distance Charges": total_long_distance,
            "Total Revenue": total_revenue
        }

        st.session_state["customer_data"] = customer_data

        st.session_state.pop(
            "prediction_result",
            None
        )

        try:

            prediction, probability = generate_prediction(
                customer_data
            )

            st.session_state["prediction_result"] = {
                "prediction": prediction,
                "probability": probability
            }

            st.success(
                "Customer details submitted successfully!"
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")

    # --------------------------------------
    # DISPLAY RESULT ON CUSTOMER FORM PAGE
    # --------------------------------------
    if "prediction_result" in st.session_state:

        result = st.session_state["prediction_result"]

        prediction = result["prediction"]
        probability = result["probability"]

        st.divider()

        st.markdown("## 🎯 Prediction Result")

        if prediction == 0:

            st.success(
                "✅ Customer is likely to Stay"
            )

            status = "Stay"
            risk = "🟢 Low Risk"

            recommendation = (
                "Customer is likely to remain. "
                "Continue providing good service."
            )

        elif prediction == 1:

            st.error(
                "⚠️ Customer is likely to Churn"
            )

            status = "Churn"
            risk = "🔴 High Risk"

            recommendation = (
                "Offer discounts, loyalty rewards, or "
                "personalized support to retain the customer."
            )

        else:

            st.info(
                "🆕 Customer is likely to Join"
            )

            status = "Join"
            risk = "🟡 New Customer"

            recommendation = (
                "Provide a smooth onboarding experience."
            )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Customer Status",
                status
            )

        with col2:
            st.metric(
                "Risk Level",
                risk
            )

        st.subheader("💡 Recommendation")

        st.write(recommendation)

        # ----------------------------------
        # STAY AND CHURN PROBABILITIES ONLY
        # ----------------------------------
        if probability is not None:

            st.subheader("📊 Prediction Confidence")

            if "Stay" in probability:

                st.write(
                    f"🟢 Stay Probability: "
                    f"{probability['Stay'] * 100:.2f}%"
                )

                st.progress(
                    probability["Stay"]
                )

            if "Churn" in probability:

                st.write(
                    f"🔴 Churn Probability: "
                    f"{probability['Churn'] * 100:.2f}%"
                )

                st.progress(
                    probability["Churn"]
                )

    elif "customer_data" in st.session_state:

        with st.expander("View Customer Details"):

            st.dataframe(
                pd.DataFrame([
                    st.session_state["customer_data"]
                ]),
                use_container_width=True
            )


# ==========================================
# PREDICTION PAGE
# ==========================================
elif page == "📊 Prediction":

    show_header(
        "🎯 Customer Churn Prediction",
        "View the latest customer prediction result."
    )

    if "prediction_result" not in st.session_state:

        st.warning(
            "No prediction available. Please enter customer details "
            "in the Customer Form section first."
        )

    else:

        result = st.session_state["prediction_result"]

        prediction = result["prediction"]
        probability = result["probability"]

        st.markdown("## 📋 Prediction Result")

        if prediction == 0:

            st.success(
                "✅ Customer is likely to Stay"
            )

            status = "Stay"
            risk = "🟢 Low Risk"

            recommendation = (
                "Continue providing good service to retain the customer."
            )

        elif prediction == 1:

            st.error(
                "⚠️ Customer is likely to Churn"
            )

            status = "Churn"
            risk = "🔴 High Risk"

            recommendation = (
                "Offer discounts, loyalty rewards, or personalized support."
            )

        else:

            st.info(
                "🆕 Customer is likely to Join"
            )

            status = "Join"
            risk = "🟡 New Customer"

            recommendation = (
                "Provide a smooth onboarding experience."
            )

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Customer Status", status)

        with col2:
            st.metric("Risk Level", risk)

        st.subheader("💡 Recommendation")

        st.write(recommendation)

        if probability is not None:

            st.subheader("📊 Prediction Confidence")

            if "Stay" in probability:

                st.write(
                    f"🟢 Stay Probability: "
                    f"{probability['Stay'] * 100:.2f}%"
                )

                st.progress(
                    probability["Stay"]
                )

            if "Churn" in probability:

                st.write(
                    f"🔴 Churn Probability: "
                    f"{probability['Churn'] * 100:.2f}%"
                )

                st.progress(
                    probability["Churn"]
                )

        st.divider()

        if "customer_data" in st.session_state:

            with st.expander("View Customer Details"):

                st.dataframe(
                    pd.DataFrame([
                        st.session_state["customer_data"]
                    ]),
                    use_container_width=True
                )


# ==========================================
# DATA VISUALIZATIONS PAGE
# ==========================================
elif page == "📈 Data Visualizations":

    show_header(
        "📈 Data Visualizations",
        "Explore customer churn patterns through graphical analysis."
    )

    st.markdown("## 📊 Customer Analysis Charts")

    images = [

        "Customer_Status.jpeg",
        "Contract_vs_Customer_Status.jpeg",
        "Monthly_Charge_Distribution.jpeg",
        "Tenure_in_Months_Distribution.jpeg",
        "Monthly_Charge_vs_Customer_Status.jpeg",
        "Internet_Type_vs_Customer_Status.jpeg",
        "Correlation_Heatmap.jpeg",
        "Gender_vs_Customer_Status.jpeg",
        "Payment_Method_vs_Customer_Status.jpeg",
        "Online_Security_vs_Customer_Status.jpeg",
        "Premium_Tech_Support_vs_Customer_Status.jpeg",
        "Total_Charges_Distribution.jpeg",
        "Total_Charges_vs_Customer_Status.jpeg",
        "Customer_Status_Distribution_Pie.jpeg",
        "Age_Distribution.jpeg",
        "Married_vs_Customer_Status.jpeg",
        "Phone_Service_vs_Customer_Status.jpeg",
        "Streaming_TV_vs_Customer_Status.jpeg"

    ]

    for i in range(0, len(images), 2):

        col1, col2 = st.columns(2)

        with col1:

            image_path = BASE_DIR / images[i]

            if image_path.exists():

                st.image(
                    str(image_path),
                    use_container_width=True
                )

            else:

                st.warning(
                    f"Image not found: {images[i]}"
                )

        if i + 1 < len(images):

            with col2:

                image_path = BASE_DIR / images[i + 1]

                if image_path.exists():

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                else:

                    st.warning(
                        f"Image not found: {images[i + 1]}"
                    )


# ==========================================
# PROJECT INFORMATION PAGE
# ==========================================
elif page == "📌 Project Information":

    show_header(
        "📌 Project Information",
        "Learn about the project objectives, dataset and methodology."
    )

    st.markdown("## Project Overview")

    st.write("""
    **Project Name:** Customer Churn Prediction

    **Objective:** Predict whether a telecom customer will churn or stay.

    **Dataset:** Telecom Customer Churn Dataset

    **Total Records:** 7,043

    **Features:** 38

    **Algorithm:** Random Forest Classifier

    **Machine Learning Type:** Supervised Learning
    """)

    st.divider()

    st.markdown("## 🎯 Project Objective")

    st.write("""
    The main objective of this project is to identify customers
    who are likely to discontinue telecom services.

    By analyzing customer details, service usage and billing
    information, the system generates predictions that can
    help companies improve customer retention.
    """)

    st.divider()

    st.markdown("## ⚙️ Project Workflow")

    steps = [

        "Collect customer data",
        "Perform data preprocessing",
        "Encode categorical variables",
        "Train the Random Forest model",
        "Enter customer details",
        "Generate customer churn predictions",
        "Analyze results using visualizations"

    ]

    for i, step in enumerate(steps, start=1):

        st.write(f"**{i}.** {step}")

    st.divider()

    st.markdown("## 🛠️ Technologies Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - Joblib
    - Streamlit
    - Matplotlib
    - Seaborn
    """)


# ==========================================
# MODEL INFORMATION PAGE
# ==========================================
elif page == "🤖 Model Information":

    show_header(
        "🤖 Model Information",
        "Technical details about the machine learning model."
    )

    st.markdown("## 🤖 Model Details")

    st.write("""
    **Algorithm:** Random Forest Classifier

    **Machine Learning Type:** Supervised Classification

    **Training Split:** 80%

    **Testing Split:** 20%
    """)

    st.divider()

    st.markdown("## 📊 Evaluation Metrics")

    st.write("""
    - Accuracy
    - Precision
    - Recall
    - F1-Score
    """)

    st.divider()

    st.markdown("## 🎯 Model Accuracy")

    st.metric(
        "Accuracy",
        "100%"
    )

    st.caption(
        "Accuracy value displayed from the original project code. "
        "Verify it against the actual test-set evaluation."
    )

    if model is not None:

        st.success(
            "Model loaded successfully."
        )

        if hasattr(model, "n_features_in_"):

            st.metric(
                "Model Input Features",
                model.n_features_in_
            )

        # Model Classes section intentionally removed.

        # Feature Importance
        if hasattr(model, "feature_importances_"):

            st.subheader("📊 Feature Importance")

            if hasattr(model, "feature_names_in_"):

                feature_names = model.feature_names_in_

            else:

                feature_names = [
                    f"Feature {i+1}"
                    for i in range(len(model.feature_importances_))
                ]

            importance_df = pd.DataFrame({

                "Feature": feature_names,

                "Importance": model.feature_importances_

            }).sort_values(
                by="Importance",
                ascending=False
            )

            st.bar_chart(
                importance_df.set_index("Feature").head(15)
            )

    else:

        st.error(
            "Model is not available."
        )

        if model_error:
            st.code(model_error)


# ==========================================
# DEVELOPER PAGE
# ==========================================
elif page == "👨‍💻 Developer":

    show_header(
        "👨‍💻 Developer",
        "Information about the developer of this project."
    )

    col1, col2 = st.columns([1, 3])

    with col1:

        photo_path = BASE_DIR / "prasad.jpeg"

        if photo_path.exists():

            st.image(
                str(photo_path),
                width=220
            )

        else:

            st.info(
                "Developer image not found."
            )

    with col2:

        st.markdown(
            "## Durga Prasad Annamdevula"
        )

        st.write("🎓 **BCA Graduate**")

        st.write(
            "💻 Machine Learning | Python | Data Science"
        )

        st.write(
            "📧 durgaprasadannamdevula41@gmail.com"
        )

        st.write(
            "🌐 Customer Churn Prediction Project"
        )

        st.markdown(
            "[🔗 GitHub Project](https://github.com/Annamdevula1/Customer-Churn-Prediction-Project)"
        )

        st.markdown(
            "[🔗 LinkedIn Profile](https://www.linkedin.com/in/durga-prasad-annamdevula-232538341)"
        )

    st.divider()

    st.markdown("## About the Developer")

    st.write("""
    This project demonstrates the application of Python,
    machine learning and Streamlit to develop an interactive
    customer churn prediction system.
    """)


# ==========================================
# FOOTER
# ==========================================
st.divider()

st.markdown("""
<div style="text-align:center; padding:10px;">

<b>📊 Customer Churn Prediction System</b>

<p>Developed using Streamlit & Machine Learning</p>

<p>© 2026 Durga Prasad Annamdevula</p>

</div>
""", unsafe_allow_html=True)

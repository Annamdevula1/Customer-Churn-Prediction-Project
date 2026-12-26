import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "customer_churn_model.pkl"
ENCODER_PATH = BASE_DIR / "label_encoders.pkl"

DATASET_CANDIDATES = [
    BASE_DIR / "customer_churn.csv",
    BASE_DIR / "Customer_Churn.csv",
    BASE_DIR / "Telco-Customer-Churn.csv",
    BASE_DIR / "telecom_customer_churn.csv",
    BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

# =========================================================
# CUSTOMER INPUT FIELDS
# =========================================================
CATEGORICAL_FIELDS = {
    "Gender": ["Male", "Female"],
    "Married": ["Yes", "No"],
    "Offer": ["Offer A", "Offer B", "Offer C", "Offer D", "Offer E"],
    "Phone Service": ["Yes", "No"],
    "Multiple Lines": ["Yes", "No"],
    "Internet Service": ["Yes", "No"],
    "Internet Type": ["DSL", "Fiber Optic", "Cable", "None"],
    "Online Security": ["Yes", "No"],
    "Online Backup": ["Yes", "No"],
    "Device Protection Plan": ["Yes", "No"],
    "Premium Tech Support": ["Yes", "No"],
    "Streaming TV": ["Yes", "No"],
    "Streaming Movies": ["Yes", "No"],
    "Unlimited Data": ["Yes", "No"],
    "Contract": ["Month-to-Month", "One Year", "Two Year"],
    "Paperless Billing": ["Yes", "No"],
    "Payment Method": [
        "Bank Withdrawal",
        "Credit Card",
        "Mailed Check"
    ],
}

NUMERIC_DEFAULTS = {
    "Age": 30,
    "Number of Dependents": 0,
    "Number of Referrals": 0,
    "Tenure in Months": 12,
    "Avg Monthly Long Distance Charges": 20.0,
    "Monthly Charge": 70.0,
    "Total Charges": 1000.0,
    "Total Refunds": 0.0,
    "Total Extra Data Charges": 0.0,
    "Total Long Distance Charges": 200.0,
    "Total Revenue": 1200.0,
}

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown(
    """
    <style>

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        color: white;
        background: linear-gradient(
            110deg,
            #123B78 0%,
            #1687D9 100%
        );
        margin-bottom: 1.2rem;
    }

    .hero h1 {
        color: white;
        margin: 0;
        font-size: 2.15rem;
    }

    .hero p {
        color: #EAF4FF;
        margin: .45rem 0 0 0;
        font-size: 1.05rem;
    }

    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,.25);
        border-radius: 13px;
        padding: 14px;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 2.7rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# LOAD MODEL AND ENCODERS
# =========================================================
@st.cache_resource
def load_model_and_encoders():

    model = (
        joblib.load(MODEL_PATH)
        if MODEL_PATH.exists()
        else None
    )

    encoders = (
        joblib.load(ENCODER_PATH)
        if ENCODER_PATH.exists()
        else {}
    )

    return model, encoders


@st.cache_data
def load_dataset(path_string):
    return pd.read_csv(path_string)


model = None
label_encoders = {}
model_error = None

try:
    model, label_encoders = load_model_and_encoders()

except Exception as exc:
    model_error = str(exc)


dataset = None

dataset_path = next(
    (p for p in DATASET_CANDIDATES if p.exists()),
    None
)

if dataset_path:

    try:
        dataset = load_dataset(str(dataset_path))

    except Exception as exc:
        st.warning(
            f"Dataset could not be loaded: {exc}"
        )

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def encode_customer(raw_values):

    encoded = raw_values.copy()

    for column, encoder in label_encoders.items():

        if column in encoded and isinstance(
            encoded[column], str
        ):

            try:
                encoded[column] = int(
                    encoder.transform(
                        [encoded[column]]
                    )[0]
                )

            except Exception as exc:

                raise ValueError(
                    f"Unknown category for {column}: "
                    f"{encoded[column]}"
                ) from exc

    input_frame = pd.DataFrame([encoded])

    if model is not None and hasattr(
        model, "feature_names_in_"
    ):

        expected_columns = list(
            model.feature_names_in_
        )

        missing = [
            c for c in expected_columns
            if c not in input_frame.columns
        ]

        for column in missing:
            input_frame[column] = 0

        input_frame = input_frame.reindex(
            columns=expected_columns
        )

    return input_frame


def status_details(prediction):

    try:
        class_value = int(prediction)

    except (TypeError, ValueError):
        class_value = prediction

    mapping = {

        0: (
            "Stay",
            "Low Risk",
            "🟢",
            "Continue providing reliable service "
            "and relevant customer support."
        ),

        1: (
            "Churn",
            "High Risk",
            "🔴",
            "Consider a retention offer, loyalty "
            "reward, or personalized support."
        ),

        2: (
            "Join",
            "New Customer",
            "🟡",
            "Provide a smooth onboarding experience "
            "and explain available services."
        )
    }

    return mapping.get(
        class_value,
        (
            str(prediction),
            "Review Required",
            "🔵",
            "Review this prediction with the customer record."
        )
    )


def find_target_column(frame):

    candidates = [
        "Customer Status",
        "Customer_Status",
        "Churn",
        "Churn Label",
        "Customer Churn",
        "Exited",
        "Status",
    ]

    for name in candidates:

        if name in frame.columns:
            return name

    return None


def display_chart_or_message(filename, caption):

    path = BASE_DIR / filename

    if path.exists():

        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )

    else:

        st.info(
            f"Chart image '{filename}' was not found. "
            "Add it to the app folder to display it."
        )


def show_hero(title, subtitle):

    st.markdown(
        f"""
        <div class="hero">

            <h1>{title}</h1>

            <p>{subtitle}</p>

        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
st.sidebar.title("📋 Navigation")

page = st.sidebar.radio(

    "Choose a section",

    [
        "🏠 Home",
        "👤 Customer Form",
        "📊 Prediction",
        "📈 Data Visualizations",
        "📌 Project Information",
        "🤖 Model Information",
        "👨‍💻 Developer",
    ],

    label_visibility="collapsed",

    key="main_navigation",
)

st.sidebar.divider()

st.sidebar.info(
    "**Customer Churn Prediction**\n\n"
    "Random Forest Classification\n\n"
    "Machine Learning Project"
)

# =========================================================
# HOME PAGE
# =========================================================
if page == "🏠 Home":

    show_hero(
        "📊 Customer Churn Prediction System",

        "Predict whether a telecom customer is likely "
        "to stay, churn, or join using a trained "
        "Random Forest model.",
    )

    if dataset is not None:

        record_count = len(dataset)
        feature_count = len(dataset.columns)

        target = find_target_column(dataset)

    else:

        record_count = "Not loaded"

        feature_count = (
            len(getattr(model, "feature_names_in_", []))
            if model is not None
            and hasattr(model, "feature_names_in_")
            else "Not available"
        )

        target = None

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "📂 Dataset Records",
        f"{record_count:,}"
        if isinstance(record_count, int)
        else record_count
    )

    c2.metric(
        "📈 Dataset Columns",
        feature_count
    )

    c3.metric(
        "🤖 Algorithm",
        "Random Forest"
    )

    c4.metric(
        "🎯 Model Status",
        "Loaded" if model is not None else "Not loaded"
    )

    st.subheader("Welcome")

    st.write(
        "This application helps explore customer information "
        "and estimate customer status. Use the navigation menu "
        "on the left to open each section independently."
    )

    st.subheader("Application Workflow")

    st.write(
        "1. Enter customer details in Customer Form."
    )

    st.write(
        "2. Open Prediction and run the saved machine learning model."
    )

    st.write(
        "3. Explore customer patterns in Data Visualizations."
    )

    st.write(
        "4. Review the methodology and model details."
    )

    if dataset is not None:

        st.subheader("Dataset Preview")

        st.caption(
            f"Loaded from: {dataset_path.name}"
        )

        st.dataframe(
            dataset.head(10),
            use_container_width=True
        )

    else:

        st.warning(
            "Dataset not detected. Place your CSV file "
            "in the same folder as app.py and add its "
            "filename to DATASET_CANDIDATES."
        )

    if model_error:

        st.error(
            f"Model loading error: {model_error}"
        )

    elif model is None:

        st.error(
            "The trained model file was not found. "
            "Place customer_churn_model.pkl in the "
            "same folder as app.py."
        )
        # =========================================================
# CUSTOMER FORM PAGE
# =========================================================
elif page == "👤 Customer Form":

    show_hero(
        "👤 Customer Information Form",
        "Enter customer details and save them for prediction."
    )

    with st.form(
        "customer_details_form",
        clear_on_submit=False
    ):

        st.subheader("Personal Information")

        left, right = st.columns(2)

        with left:

            gender = st.selectbox(
                "Gender",
                CATEGORICAL_FIELDS["Gender"]
            )

            age = st.number_input(
                "Age",
                18,
                100,
                int(NUMERIC_DEFAULTS["Age"])
            )

            married = st.selectbox(
                "Married",
                CATEGORICAL_FIELDS["Married"]
            )

            dependents = st.number_input(
                "Number of Dependents",
                0,
                10,
                0
            )

        with right:

            referrals = st.number_input(
                "Number of Referrals",
                0,
                20,
                0
            )

            tenure = st.number_input(
                "Tenure in Months",
                0,
                100,
                12
            )

            offer = st.selectbox(
                "Offer",
                CATEGORICAL_FIELDS["Offer"]
            )

        st.divider()

        st.subheader("Service Details")

        left, right = st.columns(2)

        with left:

            phone_service = st.selectbox(
                "Phone Service",
                CATEGORICAL_FIELDS["Phone Service"]
            )

            avg_long_distance = st.number_input(
                "Average Monthly Long Distance Charges",
                min_value=0.0,
                value=20.0,
                step=1.0
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                CATEGORICAL_FIELDS["Multiple Lines"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                CATEGORICAL_FIELDS["Internet Service"]
            )

            internet_type = st.selectbox(
                "Internet Type",
                CATEGORICAL_FIELDS["Internet Type"]
            )

            online_security = st.selectbox(
                "Online Security",
                CATEGORICAL_FIELDS["Online Security"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                CATEGORICAL_FIELDS["Online Backup"]
            )

        with right:

            device_protection = st.selectbox(
                "Device Protection Plan",
                CATEGORICAL_FIELDS["Device Protection Plan"]
            )

            premium_support = st.selectbox(
                "Premium Tech Support",
                CATEGORICAL_FIELDS["Premium Tech Support"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                CATEGORICAL_FIELDS["Streaming TV"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                CATEGORICAL_FIELDS["Streaming Movies"]
            )

            unlimited_data = st.selectbox(
                "Unlimited Data",
                CATEGORICAL_FIELDS["Unlimited Data"]
            )

        st.divider()

        st.subheader("Billing Information")

        left, right = st.columns(2)

        with left:

            contract = st.selectbox(
                "Contract",
                CATEGORICAL_FIELDS["Contract"]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                CATEGORICAL_FIELDS["Paperless Billing"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                CATEGORICAL_FIELDS["Payment Method"]
            )

            monthly_charge = st.number_input(
                "Monthly Charge",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=1000.0,
                step=10.0
            )

        with right:

            total_refunds = st.number_input(
                "Total Refunds",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

            total_extra_data = st.number_input(
                "Total Extra Data Charges",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

            total_long_distance = st.number_input(
                "Total Long Distance Charges",
                min_value=0.0,
                value=200.0,
                step=1.0
            )

            total_revenue = st.number_input(
                "Total Revenue",
                min_value=0.0,
                value=1200.0,
                step=10.0
            )

        save_customer = st.form_submit_button(
            "💾 Save Customer Details",
            use_container_width=True
        )

    # SAVE CUSTOMER DETAILS
    if save_customer:

        st.session_state["customer_raw"] = {

            "Gender": gender,
            "Age": age,
            "Married": married,
            "Number of Dependents": dependents,
            "Number of Referrals": referrals,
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
            "Total Revenue": total_revenue,
        }

        st.session_state.pop(
            "prediction_result",
            None
        )

        st.success(
            "Customer details saved. Open the Prediction "
            "section to run the model."
        )

        st.info(
            "Your entered details are kept in this app session; "
            "they are not saved to a database."
        )

    if "customer_raw" in st.session_state:

        with st.expander("View Saved Customer Details"):

            st.dataframe(
                pd.DataFrame(
                    [st.session_state["customer_raw"]]
                ),
                use_container_width=True
            )


# =========================================================
# PREDICTION PAGE
# =========================================================
elif page == "📊 Prediction":

    show_hero(
        "🎯 Customer Churn Prediction",
        "Run the trained Random Forest model using the saved customer details."
    )

    if model is None:

        st.error(
            "Model unavailable. Check that "
            "customer_churn_model.pkl and label_encoders.pkl "
            "are in the app folder."
        )

        if model_error:
            st.code(model_error)

    elif "customer_raw" not in st.session_state:

        st.warning(
            "No customer details have been saved yet. "
            "Open Customer Form, enter the details, "
            "and click Save Customer Details."
        )

    else:

        st.subheader(
            "Customer Details Ready for Prediction"
        )

        st.dataframe(
            pd.DataFrame(
                [st.session_state["customer_raw"]]
            ),
            use_container_width=True
        )

        if st.button(
            "🔍 Run Random Forest Prediction",
            type="primary",
            use_container_width=True
        ):

            try:

                model_input = encode_customer(
                    st.session_state["customer_raw"]
                )

                predicted_class = model.predict(
                    model_input
                )[0]

                details = status_details(
                    predicted_class
                )

                probability_info = None

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        model_input
                    )[0]

                    classes = list(
                        getattr(
                            model,
                            "classes_",
                            range(len(probabilities))
                        )
                    )

                    probability_info = {

                        status_details(cls)[0]: float(prob)

                        for cls, prob in zip(
                            classes,
                            probabilities
                        )
                    }

                st.session_state["prediction_result"] = {

                    "prediction": predicted_class,
                    "details": details,
                    "probabilities": probability_info,

                }

            except Exception as exc:

                st.error(
                    f"Prediction could not be completed: {exc}"
                )

        result = st.session_state.get(
            "prediction_result"
        )

        if result:

            name, risk, emoji, recommendation = (
                result["details"]
            )

            st.divider()

            st.subheader("Prediction Result")

            if name == "Churn":

                st.error(
                    f"{emoji} Predicted Status: {name}"
                )

            elif name == "Stay":

                st.success(
                    f"{emoji} Predicted Status: {name}"
                )

            else:

                st.info(
                    f"{emoji} Predicted Status: {name}"
                )

            a, b = st.columns(2)

            a.metric(
                "Customer Status",
                name
            )

            b.metric(
                "Risk Level",
                risk
            )

            st.markdown("**Recommendation**")

            st.write(recommendation)

            probabilities = result.get(
                "probabilities"
            )

            if probabilities:

                st.subheader(
                    "Prediction Probabilities"
                )

                for label, value in probabilities.items():

                    st.write(
                        f"**{label}: {value * 100:.2f}%**"
                    )

                    st.progress(
                        max(
                            0.0,
                            min(1.0, value)
                        )
                    )

            else:

                st.caption(
                    "This saved model does not expose "
                    "predict_proba(), so probability scores "
                    "are unavailable."
                )

            st.caption(
                "Prediction is generated by the saved model. "
                "It should be reviewed alongside business context."
            )
            # =========================================================
# DATA VISUALIZATIONS PAGE
# =========================================================
elif page == "📈 Data Visualizations":

    show_hero(
        "📈 Data Visualizations",
        "Explore customer patterns using the available dataset."
    )

    if dataset is None:

        st.warning(
            "No dataset CSV was detected. Place your dataset "
            "in the same folder as app.py and add its filename "
            "to DATASET_CANDIDATES near the top of this file."
        )

        st.subheader("Existing Chart Images")

        chart_images = [

            ("Customer_Status.jpeg", "Customer status"),

            ("Contract_vs_Customer_Status.jpeg",
             "Contract vs customer status"),

            ("Monthly_Charge_Distribution.jpeg",
             "Monthly charge distribution"),

            ("Tenure_in_Months_Distribution.jpeg",
             "Tenure distribution"),

            ("Monthly_Charge_vs_Customer_Status.jpeg",
             "Monthly charge vs customer status"),

            ("Internet_Type_vs_Customer_Status.jpeg",
             "Internet type vs customer status"),

            ("Correlation_Heatmap.jpeg",
             "Correlation heatmap"),

            ("Gender_vs_Customer_Status.jpeg",
             "Gender vs customer status"),

            ("Payment_Method_vs_Customer_Status.jpeg",
             "Payment method vs customer status"),

            ("Online_Security_vs_Customer_Status.jpeg",
             "Online security vs customer status"),

            ("Premium_Tech_Support_vs_Customer_Status.jpeg",
             "Premium support vs customer status"),

            ("Total_Charges_Distribution.jpeg",
             "Total charges distribution"),

            ("Total_Charges_vs_Customer_Status.jpeg",
             "Total charges vs customer status"),

            ("Customer_Status_Distribution_Pie.jpeg",
             "Customer status distribution"),

            ("Age_Distribution.jpeg",
             "Age distribution"),

            ("Married_vs_Customer_Status.jpeg",
             "Married vs customer status"),

            ("Phone_Service_vs_Customer_Status.jpeg",
             "Phone service vs customer status"),

            ("Streaming_TV_vs_Customer_Status.jpeg",
             "Streaming TV vs customer status"),
        ]

        for i in range(0, len(chart_images), 2):

            col_a, col_b = st.columns(2)

            with col_a:

                display_chart_or_message(
                    *chart_images[i]
                )

            if i + 1 < len(chart_images):

                with col_b:

                    display_chart_or_message(
                        *chart_images[i + 1]
                    )

    else:

        st.metric(
            "Dataset Records",
            f"{len(dataset):,}"
        )

        st.dataframe(
            dataset.head(10),
            use_container_width=True
        )

        target = find_target_column(dataset)

        numeric_columns = dataset.select_dtypes(
            include="number"
        ).columns.tolist()

        st.subheader("Interactive Chart Builder")

        available_columns = dataset.columns.tolist()

        x_col = st.selectbox(
            "Select Category / X-axis",
            available_columns,
            index=(
                available_columns.index(target)
                if target else 0
            )
        )

        y_options = numeric_columns or available_columns

        y_col = st.selectbox(
            "Select Numeric Value / Y-axis",
            y_options
        )

        chart_type = st.selectbox(
            "Chart Type",
            [
                "Bar chart",
                "Histogram",
                "Box plot",
                "Scatter plot"
            ]
        )

        try:

            if chart_type == "Bar chart":

                grouped = (
                    dataset.groupby(
                        x_col,
                        dropna=False
                    )[y_col]
                    .mean()
                    .reset_index()
                )

                fig = px.bar(
                    grouped,
                    x=x_col,
                    y=y_col,
                    title=f"Average {y_col} by {x_col}",
                    color=x_col
                )

            elif chart_type == "Histogram":

                fig = px.histogram(
                    dataset,
                    x=y_col,
                    title=f"Distribution of {y_col}"
                )

            elif chart_type == "Box plot":

                fig = px.box(
                    dataset,
                    x=x_col,
                    y=y_col,
                    title=f"{y_col} by {x_col}"
                )

            else:

                fig = px.scatter(
                    dataset,
                    x=x_col,
                    y=y_col,
                    title=f"{y_col} vs {x_col}",
                    color=(
                        target
                        if target and target != x_col
                        else None
                    )
                )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        except Exception as exc:

            st.error(
                f"Could not create this chart: {exc}"
            )

        if target:

            st.subheader(
                "Customer Status Distribution"
            )

            counts = (
                dataset[target]
                .astype(str)
                .value_counts()
                .rename_axis("Customer Status")
                .reset_index(name="Customers")
            )

            fig = px.pie(
                counts,
                names="Customer Status",
                values="Customers",
                hole=0.4
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "A customer status column was not detected, "
                "so the status distribution chart is unavailable."
            )

        with st.expander("Dataset Quality Summary"):

            st.write("Missing Values by Column")

            missing = (
                dataset.isna()
                .sum()
                .sort_values(ascending=False)
            )

            st.dataframe(
                missing[missing > 0]
                .rename("Missing values")
                .to_frame(),
                use_container_width=True
            )

            st.write(
                f"Duplicate rows: "
                f"{int(dataset.duplicated().sum())}"
            )


# =========================================================
# PROJECT INFORMATION PAGE
# =========================================================
elif page == "📌 Project Information":

    show_hero(
        "📌 Project Information",
        "Understand the problem, objectives, and workflow of this project."
    )

    st.subheader("Project Overview")

    st.write(
        "**Project Name:** Customer Churn Prediction System\n\n"
        "**Domain:** Telecommunications\n\n"
        "**Machine Learning Type:** Supervised Learning – Classification\n\n"
        "**Algorithm:** Random Forest Classifier"
    )

    st.subheader("Problem Statement")

    st.write(
        "Telecommunication companies may lose customers "
        "when customers discontinue their services. "
        "Identifying customers who may leave can help a "
        "company plan suitable customer-retention activities."
    )

    st.subheader("Project Objective")

    st.write(
        "Use customer demographic, service, tenure, and "
        "billing information to predict the customer status "
        "with a trained machine learning classification model."
    )

    st.subheader("Project Workflow")

    steps = [

        "Collect and load telecom customer data",

        "Inspect and prepare the dataset",

        "Encode categorical features using the saved label encoders",

        "Train and save a Random Forest classification model",

        "Enter customer details through the Streamlit form",

        "Generate a prediction and review the result",

        "Explore customer patterns through visualizations",

    ]

    for index, step in enumerate(steps, start=1):

        st.markdown(
            f"**{index}.** {step}"
        )

    st.subheader("Tools and Technologies")

    st.write(
        "Python · Pandas · Scikit-learn · Joblib · Streamlit · Plotly"
    )


# =========================================================
# MODEL INFORMATION PAGE
# =========================================================
elif page == "🤖 Model Information":

    show_hero(
        "🤖 Model Information",
        "Review the saved model, its input features, and available model diagnostics."
    )

    st.subheader("Model Details")

    st.write(
        "**Algorithm:** Random Forest Classifier"
    )

    st.write(
        "**Learning Type:** Supervised Classification"
    )

    if model is None:

        st.error(
            "The model file is not loaded. "
            "Check customer_churn_model.pkl."
        )

        if model_error:
            st.code(model_error)

    else:

        st.success(
            "Saved model loaded successfully."
        )

        if hasattr(model, "n_features_in_"):

            st.metric(
                "Model Input Features",
                int(model.n_features_in_)
            )

        if hasattr(model, "feature_names_in_"):

            with st.expander("View Model Feature Names"):

                st.write(
                    list(model.feature_names_in_)
                )

        if hasattr(model, "classes_"):

            st.write(
                "**Model Output Classes:**"
            )

            st.write(
                [str(x) for x in model.classes_]
            )

        if hasattr(model, "feature_importances_"):

            st.subheader("Feature Importance")

            names = (

                list(model.feature_names_in_)

                if hasattr(model, "feature_names_in_")

                else [
                    f"Feature {i+1}"
                    for i in range(
                        len(model.feature_importances_)
                    )
                ]
            )

            importance = pd.DataFrame({

                "Feature": names,

                "Importance": model.feature_importances_,

            }).sort_values(
                "Importance",
                ascending=False
            ).head(15)

            fig = px.bar(

                importance.sort_values(
                    "Importance"
                ),

                x="Importance",

                y="Feature",

                orientation="h",

                title="Top 15 Feature Importances"

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "Feature importance is not exposed by this saved model."
            )

    st.warning(
        "Accuracy, precision, recall, F1-score, and confusion "
        "matrix are not hard-coded here. They should be displayed "
        "from actual test-set evaluation results saved during "
        "model training. The previous app showed 100% accuracy, "
        "but the evaluation output was not included in the "
        "supplied app.py."
    )


# =========================================================
# DEVELOPER PAGE
# =========================================================
elif page == "👨‍💻 Developer":

    show_hero(
        "👨‍💻 Developer",
        "Information about the developer and project resources."
    )

    col1, col2 = st.columns([1, 2.5])

    with col1:

        photo = BASE_DIR / "prasad.jpeg"

        if photo.exists():

            st.image(
                str(photo),
                use_container_width=True
            )

        else:

            st.info(
                "Add prasad.jpeg to the app folder "
                "to display the developer photo."
            )

    with col2:

        st.title(
            "Durga Prasad Annamdevula"
        )

        st.write(
            "🎓 BCA Graduate"
        )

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
            "🔗 [GitHub – Customer Churn Prediction Project]"
            "(https://github.com/Annamdevula1/Customer-Churn-Prediction-Project)"
        )

        st.markdown(
            "🔗 [LinkedIn – Developer Profile]"
            "(https://www.linkedin.com/in/durga-prasad-annamdevula-232538341)"
        )

    st.divider()

    st.caption(
        "Customer Churn Prediction System · "
        "Developed using Streamlit and Machine Learning."
    )

    st.caption(
        "© 2026 Durga Prasad Annamdevula"
    )


import streamlit as st

from src.email_predictor import predict_email


# Page settings
st.set_page_config(
    page_title="Email Category Classifier",
    page_icon="📧",
    layout="wide"
)


# Animated background
st.markdown("""
<style>

.stApp {
    background-color: var(--background-color);

    background-image:
        radial-gradient(
            circle at 15% 20%,
            rgba(59, 130, 246, 0.10),
            transparent 35%
        ),
        radial-gradient(
            circle at 85% 75%,
            rgba(139, 92, 246, 0.10),
            transparent 35%
        );

    background-size: 200% 200%;
    animation: emailBackground 18s ease-in-out infinite alternate;
}

@keyframes emailBackground {
    0% {
        background-position: 0% 0%;
    }

    100% {
        background-position: 100% 100%;
    }
}

</style>
""", unsafe_allow_html=True)


# Store prediction result
if "result" not in st.session_state:
    st.session_state.result = None


def clear_email():
    st.session_state.email_input = ""
    st.session_state.result = None


# Application heading
st.title("📧 Email Category Classifier")

st.write(
    "Enter an email below to identify its category "
    "using Natural Language Processing and Machine Learning."
)

st.divider()


# Main application layout
input_column, result_column = st.columns([1.4, 1])


# Email input
with input_column:

    st.subheader("Enter Email")

    with st.form("email_form"):

        email_text = st.text_area(
            "Email Content",
            placeholder="Type or paste your email here...",
            height=220,
            key="email_input"
        )

        submitted = st.form_submit_button(
            "Classify Email",
            use_container_width=True
        )

    st.button(
        "Clear Email",
        use_container_width=True,
        on_click=clear_email
    )

    if submitted:

        if not email_text.strip():

            st.warning("Please enter some email text.")

        else:

            try:

                with st.spinner("Classifying email..."):

                    category, confidence = predict_email(email_text)

                st.session_state.result = {
                    "category": category,
                    "confidence": confidence
                }

            except Exception as error:

                st.error(f"Something went wrong: {error}")


# Display prediction
with result_column:

    st.subheader("Classification Result")

    if st.session_state.result:

        category = st.session_state.result["category"]
        confidence = st.session_state.result["confidence"]

        category_details = {
            "Work": (
                "💼",
                "Professional and office-related emails."
            ),
            "Personal": (
                "👤",
                "Private and personal communication."
            ),
            "Education": (
                "🎓",
                "Academic and learning-related emails."
            ),
            "Promotions": (
                "🏷️",
                "Offers, discounts and promotional messages."
            )
        }

        icon, description = category_details.get(
            category,
            ("📧", "Email category identified.")
        )

        with st.container(border=True):

            st.caption("PREDICTED CATEGORY")

            st.header(f"{icon} {category}")

            st.write(description)

            st.divider()

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(
                int(confidence)
            )

            st.caption(
                "Confidence represents the model's estimated "
                "probability for its prediction."
            )

    else:

        st.info(
            "Your email classification result will appear here."
        )



# Available categories
st.divider()

st.subheader("Available Categories")

category_columns = st.columns(4)

categories = [
    ("💼 Work", "Professional communication"),
    ("👤 Personal", "Personal messages"),
    ("🎓 Education", "Academic communication"),
    ("🏷️ Promotions", "Offers and advertisements")
]

for column, (name, description) in zip(
    category_columns, categories
):

    with column:

        with st.container(border=True, height=110):

            st.markdown(f"**{name}**")

            st.caption(description)


# Footer
st.divider()

st.markdown(
    """
    <div style="text-align: center;">
        Developed using Python | NLTK | Scikit-learn | Streamlit
    </div>
    """,
    unsafe_allow_html=True
)


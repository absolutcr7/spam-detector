import joblib
import streamlit as st


@st.cache_resource
def load_model():
    return joblib.load("models/spam_model.joblib")


model = load_model()

st.title("SMS Spam Detector")
st.caption("Trained on older English SMS data. It can be wrong.")

message = st.text_area("Paste a message")

if st.button("Check"):
    if not message.strip():
        st.info("Type a message first.")
    elif model.predict([message])[0] == "spam":
        st.error("This looks like spam.")
    else:
        st.success("This looks like ham (not spam).")
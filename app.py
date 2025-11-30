import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import re
import matplotlib.pyplot as plt
from datetime import date
from tensorflow.keras.models import load_model

# ================================
#  LOAD MODEL AND SCALER
# ================================
@st.cache_resource
def load_assets():
    model = load_model("instagram_fake_dnn.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_assets()

# ================================
#  UTILITY FUNCTIONS
# ================================
def count_numbers(text):
    return len(re.findall(r"\d", text))

def compute_ratios(username, fullname):
    username = username.strip()
    fullname = fullname.strip()
    len_u = len(username)
    len_f = len(fullname)
    r_u = count_numbers(username) / len_u if len_u else 0
    r_f = count_numbers(fullname) / len_f if len_f else 0
    same = 1 if username.lower() == fullname.lower() else 0
    return r_u, r_f, same


# ================================
#  GOOGLE SAFE BROWSING CHECK
# ================================
@st.cache_data(ttl=3600)
def check_url_safety(url):
    if not url or not url.startswith("http"):
        return {"safe": None}

    API_KEY = st.secrets["google"]["safe_browsing_api_key"]
    api = f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={API_KEY}"

    payload = {
        "client": {"clientId": "instagram-detector", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": [
                "MALWARE", "SOCIAL_ENGINEERING",
                "UNWANTED_SOFTWARE", "POTENTIALLY_HARMFUL_APPLICATION"
            ],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }

    try:
        response = requests.post(api, json=payload, timeout=5)
        result = response.json()
        if result.get("matches"):
            return {"safe": False, "details": result["matches"]}
        else:
            return {"safe": True, "details": None}
    except:
        return {"safe": None}


# ================================
#  MODEL PREDICTION
# ================================
def predict_fake(features):
    df = pd.DataFrame([features])
    X = df[scaler.feature_names_in_].astype(np.float32)
    X_scaled = scaler.transform(X)
    prob = float(model.predict(X_scaled, verbose=0)[0][1])
    label = "FAKE" if prob > 0.5 else "REAL"
    return prob, label


# ================================
#  UI SETUP
# ================================
st.set_page_config(page_title="Instagram Fake Account Detection", layout="wide")

# Header
col_logo, col_title = st.columns([1, 12])
with col_logo:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/e/e7/Instagram_logo_2016.svg",
        width=60
    )
with col_title:
    st.markdown(
        
        "<h2 style='color:#d62976; padding-top:10px;'>Fake Social Media Account Detection System (Instagram)</h2>",
        unsafe_allow_html=True
    )
st.write("---")


# ================================
#  FORM INPUTS
# ================================
submit_btn = False  # ensure variable exists

with st.form("instagram_form"):
    col1, col2 = st.columns(2)

    with col1:
        username = st.text_input("Username")
        fullname = st.text_input("Full Name")
        profile_pic = st.selectbox(
            "Profile Picture?", (1, 0),
            format_func=lambda x: "Yes" if x else "No"
        )
        bio = st.text_area("Bio", height=100)

        has_url = st.selectbox("Does the account have an external URL?", ("No", "Yes"))
        external_url = ""
        if has_url == "Yes":
            external_url = st.text_input("Paste External URL here")

    with col2:
        private = st.selectbox(
            "Private Account?", (0, 1),
            format_func=lambda x: "Yes" if x else "No"
        )
        posts = st.number_input("Posts", min_value=0)
        followers = st.number_input("Followers", min_value=0)
        follows = st.number_input("Following", min_value=0)
        creation_date = st.date_input(
            "Account Creation Date",
            value=date(2020, 1, 1),
            min_value=date(2005, 1, 1),
            max_value=date.today()
        )

    submit_btn = st.form_submit_button("Detect Fake Account")


# ================================
#  PREDICTION LOGIC
# ================================
if submit_btn:
    age_days = (date.today() - creation_date).days
    r_u, r_f, same = compute_ratios(username, fullname)

    features = {
        "profile pic": profile_pic,
        "nums/length username": r_u,
        "fullname words": len(fullname.split()),
        "nums/length fullname": r_f,
        "name==username": same,
        "description length": len(bio),
        "external URL": 1 if external_url else 0,
        "private": private,
        "#posts": posts,
        "#followers": followers,
        "#follows": follows,
        "account_age_days": age_days,
    }

    prob, label = predict_fake(features)
    st.session_state["prediction_result"] = (prob, label, features, external_url)
    st.session_state["show_popup"] = True


# ================================
#  POPUP RESULT DIALOG
# ================================
if st.session_state.get("show_popup", False):
    prob, label, features, external_url = st.session_state["prediction_result"]

    @st.dialog("Detection Result")
    def show_result_popup():
        col1, col2 = st.columns([2, 1])

        # --- Prediction Summary ---
        with col1:
            if label == "FAKE":
                st.error(f"FAKE ACCOUNT — {prob:.1%} probability")
            else:
                st.success(f"REAL ACCOUNT — Fake: {prob:.1%} | Real: {(1 - prob):.1%}")

        # --- URL Safety ---
        with col2:
            url_status = {"safe": None}
            if external_url:
                url_status = check_url_safety(external_url)

            if url_status["safe"] is True:
                st.success("🔗 URL is SAFE")
            elif url_status["safe"] is False:
                st.error("🔗 DANGEROUS URL DETECTED!")
                st.json(url_status["details"])
            else:
                st.info("🔗 URL not provided or not checked")

        # --- Features Used ---
        with st.expander("🔍 View Features Used"):
            st.json(features)

        # --- Probability Chart ---
        if isinstance(prob, (int, float)) and 0 <= prob <= 1:
            probabilities = {"REAL": 1 - prob, "FAKE": prob}
            labels = list(probabilities.keys())
            values = list(probabilities.values())

            fig, ax = plt.subplots(figsize=(4, 3))
            bars = ax.bar(labels, values, color=["green", "red"], width=0.5)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                        f"{height:.2f}", ha='center', va='bottom')
            ax.set_ylim(0, 1.1)
            ax.set_ylabel("Probability")
            ax.set_title("Account Probability")
            st.pyplot(fig)

    # Show popup
    show_result_popup()
    st.session_state["show_popup"] = False

import os
import re
import uuid
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from api import process_image, process_video
from auth import login, signup, oauth_authorize_url, exchange_oauth_code

st.set_page_config(page_title="Deepfake Detector", page_icon="shield", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: linear-gradient(135deg,#f7f9fc 0%,#eef3f8 100%); }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 2rem; }
.hero { border-radius: 20px; padding: 28px 32px; background: linear-gradient(135deg,#17233c,#263d66); color:white; margin-bottom:1.2rem; }
.hero p { color:#dce6f7; max-width:700px; }
.card { background:white; border:1px solid #e5eaf1; border-radius:16px; padding:20px; box-shadow:0 8px 24px rgba(31,48,74,.06); }
.result-fake { background:#fff1f1; border-left:6px solid #d84a4a; padding:18px; border-radius:12px; }
.result-real { background:#edf8f1; border-left:6px solid #2f9e67; padding:18px; border-radius:12px; }
.metric-label { color:#667085; font-size:.82rem; }
.small-note { color:#667085; font-size:.88rem; }
[data-testid="stMetric"] { background:white; border:1px solid #e8edf3; border-radius:12px; padding:12px; }
</style>
""", unsafe_allow_html=True)


def init_state():
    if "user" not in st.session_state:
        st.session_state.user = None


def login_page():
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown("""
        <div class="hero">
          <h1>Deepfake Detector</h1>
          <p>Upload an image or video to understand the model's confidence and whether it appears authentic or manipulated.</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("### A clearer safety check")
        c1, c2, c3 = st.columns(3)
        c1.info("**1. Upload**\nChoose a clear image or video")
        c2.info("**2. Analyze**\nThe model detects visible faces")
        c3.info("**3. Understand**\nReview confidence and metrics")

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs(["Sign in", "Create account"])
        with tab_login:
            identifier = st.text_input("Email or phone", key="login_identifier")
            password = st.text_input("Password", type="password", key="login_password")
            if st.button("Sign in", type="primary", use_container_width=True):
                user = login(identifier, password)
                if user:
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Sign-in details were not recognized.")

        with tab_signup:
            name = st.text_input("Full name")
            email = st.text_input("Email", key="signup_email")
            phone = st.text_input("Phone number", key="signup_phone")
            new_password = st.text_input("Password (8+ characters)", type="password", key="signup_password")
            if st.button("Create account", use_container_width=True):
                success, message = signup(email, phone, new_password, name)
                if success:
                    st.success(message)
                else:
                    st.error(message)

        st.markdown("<p class='small-note' style='text-align:center'>or continue with</p>", unsafe_allow_html=True)
        try:
            base_url = st.context.url or "http://localhost:8501"
        except Exception:
            base_url = "http://localhost:8501"
        redirect_uri = base_url.rstrip("/")
        providers = [("Google", "google"), ("Facebook", "facebook"), ("GitHub", "github")]
        for name, provider in providers:
            url = oauth_authorize_url(provider, f"{redirect_uri}?provider={provider}")
            if url:
                st.link_button(f"Continue with {name}", url, use_container_width=True)
            else:
                st.caption(f"{name} login needs OAuth credentials in Streamlit secrets.")
        st.markdown('</div>', unsafe_allow_html=True)


def normalize_label(value):
    text = str(value).strip().lower()
    if text in {"0", "real", "authentic", "benign", "negative", "legit", "true"}:
        return "real"
    if text in {"1", "fake", "deepfake", "manipulated", "positive", "synthetic"}:
        return "fake"
    return text


def evaluation_page():
    st.subheader("Model evaluation")
    st.caption("Upload labeled predictions to calculate accuracy, precision, recall, F1 and a confusion matrix.")
    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    if uploaded:
        try:
            frame = pd.read_csv(uploaded)
        except Exception:
            st.error("Could not read that CSV file.")
            return
        st.write("Preview")
        st.dataframe(frame.head(), use_container_width=True)

        actual_candidates = [c for c in frame.columns if c.lower() in {"actual", "true", "label", "ground_truth", "y_true"}]
        pred_candidates = [c for c in frame.columns if c.lower() in {"predicted", "prediction", "pred", "y_pred", "label_pred"}]
        actual_col = st.selectbox("Actual label column", actual_candidates or list(frame.columns), key="actual_col")
        remaining = [c for c in frame.columns if c != actual_col]
        pred_col = st.selectbox("Predicted label column", pred_candidates or remaining, key="pred_col")

        if st.button("Calculate metrics", type="primary"):
            actual = frame[actual_col].map(normalize_label)
            predicted = frame[pred_col].map(normalize_label)
            valid = actual.isin(["real", "fake"]) & predicted.isin(["real", "fake"])
            actual = actual[valid]
            predicted = predicted[valid]
            if actual.empty:
                st.error("No supported labels found. Use real/fake or 0/1 values.")
                return

            precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted, labels=["fake", "real"], average=None, zero_division=0)
            fake_precision, real_precision = precision
            fake_recall, real_recall = recall
            fake_f1, real_f1 = f1
            accuracy = accuracy_score(actual, predicted)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{accuracy:.1%}")
            m2.metric("Fake precision", f"{fake_precision:.1%}")
            m3.metric("Fake recall", f"{fake_recall:.1%}")
            m4.metric("Fake F1", f"{fake_f1:.1%}")

            st.markdown("#### Per-class summary")
            summary = pd.DataFrame({
                "Class": ["Fake", "Real"],
                "Precision": [fake_precision, real_precision],
                "Recall": [fake_recall, real_recall],
                "F1 score": [fake_f1, real_f1],
            })
            st.dataframe(summary.style.format({"Precision":"{:.1%}", "Recall":"{:.1%}", "F1 score":"{:.1%}"}), use_container_width=True)

            matrix = confusion_matrix(actual, predicted, labels=["real", "fake"])
            fig, ax = plt.subplots(figsize=(6, 4.5))
            im = ax.imshow(matrix, cmap="Blues")
            ax.set_xticks([0, 1], ["Real", "Fake"])
            ax.set_yticks([0, 1], ["Real", "Fake"])
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("Actual label")
            for row in range(2):
                for col in range(2):
                    ax.text(col, row, matrix[row, col], ha="center", va="center", color="white" if matrix[row, col] > matrix.max()/2 else "black", fontsize=14)
            fig.colorbar(im, ax=ax)
            st.pyplot(fig, clear_figure=True)


def detector_page():
    st.subheader("New analysis")
    controls, preview = st.columns([0.42, 0.58], gap="large")
    with controls:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        file_type = st.radio("Content type", ["Image", "Video"], horizontal=True)
        model = st.selectbox("Detection model", ["EfficientNetAutoAttB4", "EfficientNetB4", "EfficientNetB4ST", "EfficientNetAutoAttB4ST"])
        dataset = st.radio("Training dataset", ["DFDC", "FFPP"], horizontal=True)
        threshold = st.slider("Fake threshold", 0.05, 0.95, 0.50, 0.05)
        frames = st.slider("Video frames to sample", 10, 150, 50, 10) if file_type == "Video" else None
        uploaded = st.file_uploader("Choose a file", type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "mov", "avi", "mkv", "webm"])
        st.markdown('</div>', unsafe_allow_html=True)

    with preview:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        if uploaded:
            if file_type == "Image":
                try:
                    image = Image.open(uploaded).convert("RGB")
                    st.image(image, caption="Uploaded image", use_container_width=True)
                except Exception:
                    st.error("That image could not be opened.")
            else:
                st.video(uploaded)

            analyze = st.button("Analyze content", type="primary", use_container_width=True)
            if analyze:
                with st.spinner("Analyzing faces and preparing the result..."):
                    if file_type == "Image":
                        result, probability = process_image(uploaded, model, dataset, threshold)
                    else:
                        filename = UPLOAD_DIR if False else None
                        video_path = Path("uploads") / f"video-{uuid.uuid4().hex}-{re.sub(r'[^A-Za-z0-9_.-]', '_', uploaded.name)}"
                        video_path.parent.mkdir(parents=True, exist_ok=True)
                        video_path.write_bytes(uploaded.getvalue())
                        try:
                            result, probability = process_video(str(video_path), model, dataset, threshold, frames)
                        finally:
                            video_path.unlink(missing_ok=True)

                if isinstance(result, str) and result.startswith("error:"):
                    st.warning(result.removeprefix("error:").strip())
                else:
                    is_fake = result == "fake"
                    class_name = "result-fake" if is_fake else "result-real"
                    label = "Likely deepfake" if is_fake else "Likely authentic"
                    confidence = probability * 100
                    st.markdown(f'<div class="{class_name}"><h3>{label}</h3><p>The model assigned a fake probability of <strong>{confidence:.1f}%</strong>.</p></div>', unsafe_allow_html=True)
                    r1, r2 = st.columns(2)
                    r1.metric("Fake probability", f"{confidence:.1f}%")
                    r2.metric("Decision threshold", f"{threshold:.0%}")
                    st.caption("AI results are probabilistic and should be reviewed by a human; a real-looking result is not proof of authenticity.")
        else:
            st.info("Upload a clear image or video to begin.")
        st.markdown('</div>', unsafe_allow_html=True)


def main():
    init_state()

    params = st.query_params
    if params.get("code") and params.get("provider"):
        provider = params.get("provider")
        state = params.get("state")
        if state == st.session_state.get("oauth_state"):
            try:
                base_url = st.context.url or "http://localhost:8501"
                profile = exchange_oauth_code(provider, params.get("code"), f"{base_url.rstrip('/')}?provider={provider}")
                if profile:
                    st.session_state.user = {"id": None, "email": profile.get("email"), "phone": None, "display_name": profile.get("display_name")}
                else:
                    st.warning("The social sign-in could not be completed.")
            except Exception:
                st.warning("The social sign-in could not be completed.")
        st.query_params.clear()

    if not st.session_state.user:
        login_page()
        return

    top, account = st.columns([0.75, 0.25])
    top.markdown("# Deepfake Detector")
    with account:
        name = st.session_state.user.get("display_name") or st.session_state.user.get("email") or "User"
        st.write(f"👤 {name}")
        if st.button("Sign out"):
            st.session_state.user = None
            st.rerun()

    analysis_tab, evaluation_tab = st.tabs(["Analyze media", "Evaluate model"])
    with analysis_tab:
        detector_page()
    with evaluation_tab:
        evaluation_page()


if __name__ == "__main__":
    main()

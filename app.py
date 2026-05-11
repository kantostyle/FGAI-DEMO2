import streamlit as st
import pandas as pd
import plotly.express as px
import tempfile
import numpy as np
from PIL import Image

from utils.model_loader import load_models
from utils.predictor import predict_emotion
from utils.video_analysis import analyze_video
from utils.webcam_processor import webcam_mode

# ======================================================
# 페이지 설정
# ======================================================

st.set_page_config(
    page_title="FGAI Emotion Platform",
    layout="wide"
)

# ======================================================
# 제목
# ======================================================

st.title("FGAI Emotion Flow Analysis Platform")

st.markdown("""
AI-based Emotion Timeline & Group Dynamics Analysis
""")

# ======================================================
# 모델 로드
# ======================================================

model = load_models()

# ======================================================
# Sidebar
# ======================================================

st.sidebar.title("Menu")

mode = st.sidebar.selectbox(
    "Select Analysis Mode",
    [
        "Image Analysis",
        "Video Emotion Timeline",
        "Real-time Webcam"
    ]
)

# ======================================================
# 이미지 분석
# ======================================================

if mode == "Image Analysis":

    st.header("Image Emotion Analysis")

    uploaded_image = st.file_uploader(
        "Upload Image",
        type=["jpg", "png", "jpeg"]
    )

    if uploaded_image:

        image = Image.open(uploaded_image)

        image_np = np.array(image)

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        emotion, confidence, probs = predict_emotion(
               models,
               image_np
         )

        with col2:

            st.subheader("Prediction Result")

            st.metric(
                "Emotion",
                emotion
            )

            st.metric(
                "Confidence",
                f"{confidence:.2%}"
            )

            df = pd.DataFrame({
                "Emotion": [
                    "happy",
                    "neutral",
                    "sadness",
                    "anger",
                    "panic"
                ],
                "Probability": probs
            })

            fig = px.bar(
                df,
                x="Emotion",
                y="Probability",
                title="Emotion Probability"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

# ======================================================
# 영상 분석
# ======================================================

elif mode == "Video Emotion Timeline":

    st.header("Video Emotion Flow Analysis")

    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video:

        tfile = tempfile.NamedTemporaryFile(
            delete=False
        )

        tfile.write(uploaded_video.read())

        with st.spinner("Analyzing Video..."):

            df = analyze_video(
                models,
                tfile.name
            )

        st.success("Analysis Complete")

        # ==================================================
        # 현재 상태 카드
        # ==================================================

        latest = df.iloc[-1]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Current Emotion",
                latest["Emotion"]
            )

        with col2:
            st.metric(
                "Confidence",
                f"{latest['Confidence']:.2%}"
            )

        with col3:
            st.metric(
                "Panic Level",
                f"{latest['Panic']:.2%}"
            )

        # ==================================================
        # Emotion Timeline
        # ==================================================

        st.subheader("Emotion Timeline")

        fig1 = px.line(
            df,
            x="Frame",
            y="Confidence",
            color="Emotion",
            markers=True,
            title="Emotion Flow Timeline"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

        # ==================================================
        # Panic Flow
        # ==================================================

        st.subheader("Panic Flow")

        fig2 = px.line(
            df,
            x="Frame",
            y="Panic",
            title="Panic Increase"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        # ==================================================
        # 감정 분포
        # ==================================================

        st.subheader("Emotion Distribution")

        dist = df["Emotion"].value_counts()

        fig3 = px.pie(
            names=dist.index,
            values=dist.values
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

        # ==================================================
        # Emotion Shift
        # ==================================================

        st.subheader("Emotion Shift Detection")

        shifts = []

        for i in range(1, len(df)):

            prev_emotion = df.iloc[i - 1]["Emotion"]

            current_emotion = df.iloc[i]["Emotion"]

            if prev_emotion != current_emotion:

                shifts.append(
                    f"{prev_emotion} → {current_emotion}"
                )

        if shifts:

            for shift in shifts:
                st.warning(shift)

        else:
            st.info("No Major Emotion Shift")

# ======================================================
# 웹캠 분석
# ======================================================

elif mode == "Real-time Webcam":

    webcam_mode(models)
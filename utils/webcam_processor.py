import streamlit as st
import pandas as pd
import plotly.express as px
import cv2
import av
import time

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase
)

from utils.predictor import predict_emotion

emotion_data = []

def webcam_mode(models):

    st.header(
        "Real-time Webcam Emotion Analysis"
    )

    chart_area = st.empty()

    class EmotionProcessor(VideoProcessorBase):

        def recv(self, frame):

            img = frame.to_ndarray(
                format="bgr24"
            )

            emotion, confidence, probs = predict_emotion(
                models,
                img
            )

            # 현재 감정 표시
            cv2.putText(
                img,
                f"{emotion} ({confidence:.2f})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Panic Alert
            if probs[4] > 0.7:

                cv2.putText(
                    img,
                    "PANIC DETECTED",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

            # 데이터 저장
            emotion_data.append({

                "Time": time.time(),

                "Emotion": emotion,

                "Confidence": confidence,

                "Panic": probs[4]
            })

            # 실시간 그래프
            if len(emotion_data) > 5:

                df = pd.DataFrame(
                    emotion_data
                )

                fig = px.line(
                    df,
                    x="Time",
                    y="Panic",
                    title="Real-time Panic Timeline"
                )

                chart_area.plotly_chart(
                    fig,
                    use_container_width=True
                )

            return av.VideoFrame.from_ndarray(
                img,
                format="bgr24"
            )

    webrtc_streamer(

        key="emotion-webcam",

        video_processor_factory=EmotionProcessor,

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        async_processing=True
    )
import cv2
import pandas as pd

from utils.predictor import predict_emotion

def analyze_video(models, video_path):

    cap = cv2.VideoCapture(video_path)

    emotion_history = []

    frame_count = 0

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # 10프레임마다 분석
        if frame_count % 10 == 0:

            emotion, confidence, probs = predict_emotion(
                models,
                frame
            )

            emotion_history.append({

                "Frame": frame_count,

                "Emotion": emotion,

                "Confidence": confidence,

                "Panic": probs[4]
            })

    cap.release()

    df = pd.DataFrame(emotion_history)

    return df
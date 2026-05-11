import torch
import cv2
import numpy as np

from utils.preprocess import transform

EMOTIONS = [
    "happy",
    "neutral",
    "sadness",
    "anger",
    "panic"
]

def predict_emotion(models, frame):

    # =====================================================
    # BGR → RGB
    # =====================================================

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # =====================================================
    # 전처리
    # =====================================================

    tensor = transform(frame)

    tensor = tensor.unsqueeze(0)

    # =====================================================
    # Ensemble Prediction
    # =====================================================

    probs_list = []

    with torch.no_grad():

        for model in models:

            output = model(tensor)

            probs = torch.softmax(
                output,
                dim=1
            )

            probs_list.append(
                probs.numpy()
            )

    # =====================================================
    # 평균 확률 계산
    # =====================================================

    avg_probs = np.mean(
        probs_list,
        axis=0
    )

    pred = np.argmax(avg_probs)

    confidence = np.max(avg_probs)

    emotion = EMOTIONS[pred]

    return (
        emotion,
        confidence,
        avg_probs[0]
    )
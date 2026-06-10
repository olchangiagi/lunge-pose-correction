# scripts/lunge_realtime_feedback.py
import cv2
import torch
import joblib
import numpy as np
from pathlib import Path
from scripts.make_lunge_features import extract_features_from_frame, get_point  # 기존 함수 재활용

# ------------------------
# 경로 설정
# ------------------------
MODEL_PATH = Path("models/lunge_mlp.pth")
SCALER_PATH = Path("models/lunge_scaler.pkl")

# feature 컬럼 정의 (make_lunge_features.py와 동일)
FEATURE_COLS = [
    "left_knee_angle", "right_knee_angle",
    "left_hip_angle", "right_hip_angle",
    "torso_angle",
    "left_knee_ankle_x_diff", "right_knee_ankle_x_diff",
    "hip_width", "knee_width", "ankle_width",
    "left_leg_length", "right_leg_length"
]

# 라벨 및 피드백
LABELS = ["normal", "shallow", "torso_lean"]
FEEDBACK = {
    "normal": "자세가 정상입니다.",
    "shallow": "깊이가 부족합니다. 무릎을 더 굽혀주세요.",
    "torso_lean": "상체가 너무 숙여졌습니다. 상체를 세워주세요.",
}

# ------------------------
# MLP 모델 정의 (train_lunge_mlp.py와 동일)
# ------------------------
class LungeMLP(torch.nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(input_size, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.model(x)

# ------------------------
# 모델 불러오기
# ------------------------
model = LungeMLP(input_size=len(FEATURE_COLS), num_classes=3)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

scaler = joblib.load(SCALER_PATH)

# ------------------------
# 카메라 또는 동영상 입력
# ------------------------
VIDEO_SOURCE = 0  # 0 = 웹캠, 또는 파일 경로 지정 가능
cap = cv2.VideoCapture(VIDEO_SOURCE)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # TODO: 여기서 OpenPose, Mediapipe, 혹은 AI Hub 3D 추출 코드로 frame에서 pts 생성
    # 현재는 예시로 랜덤 pts 생성 (실제 사용시 교체)
    pts = {
        "Left Hip": {"x": 0, "y": 0, "z": 0},
        "Right Hip": {"x": 0, "y": 0, "z": 0},
        "Left Knee": {"x": 0, "y": 0, "z": 0},
        "Right Knee": {"x": 0, "y": 0, "z": 0},
        "Left Ankle": {"x": 0, "y": 0, "z": 0},
        "Right Ankle": {"x": 0, "y": 0, "z": 0},
        "Left Shoulder": {"x": 0, "y": 0, "z": 0},
        "Right Shoulder": {"x": 0, "y": 0, "z": 0},
        "Neck": {"x": 0, "y": 0, "z": 0},
        "Waist": {"x": 0, "y": 0, "z": 0},
    }

    # feature 추출
    features = extract_features_from_frame(pts)
    x_input = np.array([features[f] for f in FEATURE_COLS], dtype=np.float32).reshape(1, -1)
    x_input = scaler.transform(x_input)
    x_tensor = torch.tensor(x_input, dtype=torch.float32)

    # 예측
    with torch.no_grad():
        output = model(x_tensor)
        pred_idx = torch.argmax(output, dim=1).item()
        label = LABELS[pred_idx]
        feedback = FEEDBACK[label]

    # 화면에 출력
    cv2.putText(frame, f"Prediction: {label}", (30, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Feedback: {feedback}", (30, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Lunge Realtime Feedback", frame)

    key = cv2.waitKey(1)
    if key == 27:  # ESC 종료
        break

cap.release()
cv2.destroyAllWindows()
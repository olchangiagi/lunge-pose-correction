import pandas as pd
import torch
import torch.nn as nn
import joblib
from pathlib import Path

# ------------------------
# 경로 설정
# ------------------------
FEATURE_CSV = Path("data/processed/lunge_features.csv")
MODEL_PATH = Path("models/lunge_mlp.pth")
SCALER_PATH = Path("models/lunge_scaler.pkl")

# ------------------------
# MLP 모델 정의
# ------------------------
class LungeMLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.model(x)

# ------------------------
# 피드백 메시지 정의
# ------------------------
LABELS = ["normal", "shallow", "torso_lean"]
FEEDBACK = {
    "normal": "자세가 정상입니다.",
    "shallow": "깊이가 부족합니다. 무릎을 더 굽혀주세요.",
    "torso_lean": "상체가 너무 숙여졌습니다. 상체를 세워주세요.",
}

# ------------------------
# CSV 읽기 및 스케일링
# ------------------------
df = pd.read_csv(FEATURE_CSV)

feature_cols = [
    "left_knee_angle",
    "right_knee_angle",
    "left_hip_angle",
    "right_hip_angle",
    "torso_angle",
    "left_knee_ankle_x_diff",
    "right_knee_ankle_x_diff",
    "hip_width",
    "knee_width",
    "ankle_width",
    "left_leg_length",
    "right_leg_length",
]

# 결측치 제거
df = df.dropna(subset=feature_cols).copy()

# 스케일러 불러오기
scaler = joblib.load(SCALER_PATH)
X = scaler.transform(df[feature_cols].values)

X_tensor = torch.tensor(X, dtype=torch.float32)

# ------------------------
# 모델 불러오기
# ------------------------
model = LungeMLP(input_size=len(feature_cols), num_classes=3)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

# ------------------------
# 예측
# ------------------------
with torch.no_grad():
    outputs = model(X_tensor)
    preds = torch.argmax(outputs, dim=1).numpy()

# ------------------------
# 피드백 생성
# ------------------------
df["pred_label"] = [LABELS[i] for i in preds]
df["feedback"] = [FEEDBACK[label] for label in df["pred_label"]]

# ------------------------
# 결과 저장
# ------------------------
OUTPUT_CSV = Path("data/processed/lunge_feedback.csv")
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print(f"프레임별 피드백 CSV 생성 완료: {OUTPUT_CSV}")
print()
print("샘플 피드백 10개:")
print(df[["file_path","frame_idx","pred_label","feedback"]].head(10))
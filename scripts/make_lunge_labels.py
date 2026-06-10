import pandas as pd
from pathlib import Path

INPUT_CSV = Path("data/processed/lunge_features.csv")
OUTPUT_CSV = Path("data/processed/lunge_labeled_features.csv")

df = pd.read_csv(INPUT_CSV)

# 숫자형 변환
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

for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 결측치 제거
df = df.dropna(subset=feature_cols).copy()

def make_label(row):
    left_knee = row["left_knee_angle"]
    right_knee = row["right_knee_angle"]
    torso = row["torso_angle"]

    # 양쪽 무릎 중 더 많이 굽혀진 쪽을 앞다리 후보로 사용
    front_knee_angle = min(left_knee, right_knee)

    # 1. 깊이 부족
    if front_knee_angle > 135:
        return "shallow"

    # 2. 상체 과도한 숙임
    if torso > 25:
        return "torso_lean"

    # 3. 정상
    return "normal"

df["label"] = df.apply(make_label, axis=1)

label_map = {
    "normal": 0,
    "shallow": 1,
    "torso_lean": 2,
}

df["label_id"] = df["label"].map(label_map)

df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print("라벨 생성 완료")
print(f"저장 위치: {OUTPUT_CSV}")
print()
print("라벨 분포:")
print(df["label"].value_counts())
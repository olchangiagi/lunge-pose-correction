import cv2
import math
import time
import joblib
import torch
import numpy as np
import mediapipe as mp
from pathlib import Path
from collections import deque, Counter
from PIL import ImageFont, ImageDraw, Image


mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# =========================================================
# 경로 설정
# =========================================================
MODEL_PATH = Path("models/lunge_mlp.pth")
SCALER_PATH = Path("models/lunge_scaler.pkl")

# 웹캠 사용: 0
# 동영상 사용 예시: "data/samples/lunge_test.mp4"
VIDEO_SOURCE = "data/samples/k400_lunge_4OpdPRG8Hxg.mp4"

# 예측 안정화를 위한 최근 프레임 개수
SMOOTHING_WINDOW = 7

# =========================================================
# 모델 입력 feature
# train_lunge_mlp.py와 반드시 동일해야 함
# =========================================================
FEATURE_COLS = [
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

LABELS = ["normal", "shallow", "torso_lean"]

FEEDBACK = {
    "normal": "좋은 자세입니다.",
    "shallow": "깊이가 부족합니다. 무릎을 더 굽혀주세요.",
    "torso_lean": "상체가 너무 숙여졌습니다. 가슴을 펴고 상체를 세워주세요.",
}

LABEL_KR = {
    "normal": "정상 자세",
    "shallow": "깊이 부족",
    "torso_lean": "상체 숙임",
}


# =========================================================
# MLP 모델 정의
# train_lunge_mlp.py와 구조가 같아야 함
# =========================================================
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


# =========================================================
# 기본 수학 함수
# =========================================================
def distance_3d(a, b):
    if a is None or b is None:
        return None

    return math.sqrt(
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2 +
        (a[2] - b[2]) ** 2
    )


def calculate_angle_3d(a, b, c):
    """
    b를 기준으로 a-b-c 각도 계산
    """
    if a is None or b is None or c is None:
        return None

    ba = [a[i] - b[i] for i in range(3)]
    bc = [c[i] - b[i] for i in range(3)]

    dot = sum(ba[i] * bc[i] for i in range(3))
    norm_ba = math.sqrt(sum(v * v for v in ba))
    norm_bc = math.sqrt(sum(v * v for v in bc))

    if norm_ba == 0 or norm_bc == 0:
        return None

    cos_angle = dot / (norm_ba * norm_bc)
    cos_angle = max(-1.0, min(1.0, cos_angle))

    return math.degrees(math.acos(cos_angle))


def torso_angle_from_vertical(neck, waist):
    """
    Neck-Waist 선이 수직축에서 얼마나 기울었는지 계산
    """
    if neck is None or waist is None:
        return None

    dx = neck[0] - waist[0]
    dy = neck[1] - waist[1]
    dz = neck[2] - waist[2]

    horizontal = math.sqrt(dx * dx + dz * dz)

    if dy == 0:
        return 90.0

    angle = math.degrees(math.atan2(horizontal, abs(dy)))
    return angle


# =========================================================
# MediaPipe landmark → AIHub 스타일 pts 변환
# =========================================================
def landmark_to_point(landmarks, landmark_id, image_width, image_height):
    lm = landmarks[landmark_id]

    # MediaPipe는 x,y가 0~1 정규화 좌표
    # AIHub처럼 어느 정도 픽셀 기반 좌표로 변환
    x = lm.x * image_width
    y = (1.0 - lm.y) * image_height  # AIHub 데이터처럼 위쪽이 큰 y가 되도록 반전
    z = lm.z * image_width

    return [float(x), float(y), float(z)]


def midpoint(a, b):
    if a is None or b is None:
        return None

    return [
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
        (a[2] + b[2]) / 2,
    ]


def mediapipe_to_pts(results, image_width, image_height):
    if not results.pose_landmarks:
        return None

    lm = results.pose_landmarks.landmark
    pose_landmark = mp_pose.PoseLandmark

    left_shoulder = landmark_to_point(lm, pose_landmark.LEFT_SHOULDER.value, image_width, image_height)
    right_shoulder = landmark_to_point(lm, pose_landmark.RIGHT_SHOULDER.value, image_width, image_height)

    left_hip = landmark_to_point(lm, pose_landmark.LEFT_HIP.value, image_width, image_height)
    right_hip = landmark_to_point(lm, pose_landmark.RIGHT_HIP.value, image_width, image_height)

    left_knee = landmark_to_point(lm, pose_landmark.LEFT_KNEE.value, image_width, image_height)
    right_knee = landmark_to_point(lm, pose_landmark.RIGHT_KNEE.value, image_width, image_height)

    left_ankle = landmark_to_point(lm, pose_landmark.LEFT_ANKLE.value, image_width, image_height)
    right_ankle = landmark_to_point(lm, pose_landmark.RIGHT_ANKLE.value, image_width, image_height)

    left_foot = landmark_to_point(lm, pose_landmark.LEFT_FOOT_INDEX.value, image_width, image_height)
    right_foot = landmark_to_point(lm, pose_landmark.RIGHT_FOOT_INDEX.value, image_width, image_height)

    neck = midpoint(left_shoulder, right_shoulder)
    waist = midpoint(left_hip, right_hip)

    pts = {
        "Left Shoulder": left_shoulder,
        "Right Shoulder": right_shoulder,
        "Left Hip": left_hip,
        "Right Hip": right_hip,
        "Left Knee": left_knee,
        "Right Knee": right_knee,
        "Left Ankle": left_ankle,
        "Right Ankle": right_ankle,
        "Left Foot": left_foot,
        "Right Foot": right_foot,
        "Neck": neck,
        "Waist": waist,
    }

    return pts


# =========================================================
# pts → feature 계산
# =========================================================
def extract_features_from_pts(pts):
    left_shoulder = pts.get("Left Shoulder")
    right_shoulder = pts.get("Right Shoulder")

    left_hip = pts.get("Left Hip")
    right_hip = pts.get("Right Hip")

    left_knee = pts.get("Left Knee")
    right_knee = pts.get("Right Knee")

    left_ankle = pts.get("Left Ankle")
    right_ankle = pts.get("Right Ankle")

    neck = pts.get("Neck")
    waist = pts.get("Waist")

    left_knee_angle = calculate_angle_3d(left_hip, left_knee, left_ankle)
    right_knee_angle = calculate_angle_3d(right_hip, right_knee, right_ankle)

    left_hip_angle = calculate_angle_3d(left_shoulder, left_hip, left_knee)
    right_hip_angle = calculate_angle_3d(right_shoulder, right_hip, right_knee)

    torso_angle = torso_angle_from_vertical(neck, waist)

    left_knee_ankle_x_diff = None
    right_knee_ankle_x_diff = None

    if left_knee is not None and left_ankle is not None:
        left_knee_ankle_x_diff = left_knee[0] - left_ankle[0]

    if right_knee is not None and right_ankle is not None:
        right_knee_ankle_x_diff = right_knee[0] - right_ankle[0]

    hip_width = distance_3d(left_hip, right_hip)
    knee_width = distance_3d(left_knee, right_knee)
    ankle_width = distance_3d(left_ankle, right_ankle)

    left_upper_leg = distance_3d(left_hip, left_knee)
    left_lower_leg = distance_3d(left_knee, left_ankle)
    right_upper_leg = distance_3d(right_hip, right_knee)
    right_lower_leg = distance_3d(right_knee, right_ankle)

    left_leg_length = None
    right_leg_length = None

    if left_upper_leg is not None and left_lower_leg is not None:
        left_leg_length = left_upper_leg + left_lower_leg

    if right_upper_leg is not None and right_lower_leg is not None:
        right_leg_length = right_upper_leg + right_lower_leg

    features = {
        "left_knee_angle": left_knee_angle,
        "right_knee_angle": right_knee_angle,
        "left_hip_angle": left_hip_angle,
        "right_hip_angle": right_hip_angle,
        "torso_angle": torso_angle,
        "left_knee_ankle_x_diff": left_knee_ankle_x_diff,
        "right_knee_ankle_x_diff": right_knee_ankle_x_diff,
        "hip_width": hip_width,
        "knee_width": knee_width,
        "ankle_width": ankle_width,
        "left_leg_length": left_leg_length,
        "right_leg_length": right_leg_length,
    }

    return features


def features_to_array(features):
    values = []

    for col in FEATURE_COLS:
        value = features.get(col)

        if value is None or np.isnan(value):
            return None

        values.append(value)

    return np.array(values, dtype=np.float32).reshape(1, -1)


# =========================================================
# 한글 텍스트 출력
# =========================================================
def draw_korean_text(frame, text, position, font_size=28):
    """
    Windows 기준 맑은고딕 사용.
    없으면 기본 cv2 영어 출력으로 대체.
    """
    try:
        font_path = "C:/Windows/Fonts/malgun.ttf"
        font = ImageFont.truetype(font_path, font_size)

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)

        x, y = position

        # 배경 박스
        bbox = draw.textbbox((x, y), text, font=font)
        draw.rectangle(
            [bbox[0] - 8, bbox[1] - 6, bbox[2] + 8, bbox[3] + 6],
            fill=(0, 0, 0)
        )

        draw.text((x, y), text, font=font, fill=(255, 255, 255))

        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    except Exception:
        cv2.putText(
            frame,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        return frame


# =========================================================
# 메인 실행
# =========================================================
def main():
    if not MODEL_PATH.exists():
        print(f"모델 파일이 없습니다: {MODEL_PATH}")
        return

    if not SCALER_PATH.exists():
        print(f"스케일러 파일이 없습니다: {SCALER_PATH}")
        return

    scaler = joblib.load(SCALER_PATH)

    model = LungeMLP(input_size=len(FEATURE_COLS), num_classes=3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    cap = cv2.VideoCapture(VIDEO_SOURCE)

    if not cap.isOpened():
        print("카메라 또는 동영상을 열 수 없습니다.")
        print("VIDEO_SOURCE 값을 확인하세요.")
        return

    pred_history = deque(maxlen=SMOOTHING_WINDOW)

    prev_time = time.time()

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            label = None
            feedback = "사람의 전신이 보이도록 카메라를 맞춰주세요."

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                pts = mediapipe_to_pts(results, w, h)
                features = extract_features_from_pts(pts)
                x = features_to_array(features)

                if x is not None:
                    x_scaled = scaler.transform(x)
                    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

                    with torch.no_grad():
                        output = model(x_tensor)
                        probs = torch.softmax(output, dim=1).numpy()[0]
                        pred_idx = int(np.argmax(probs))

                    pred_history.append(pred_idx)

                    # 최근 예측값 다수결로 안정화
                    stable_pred_idx = Counter(pred_history).most_common(1)[0][0]

                    label = LABELS[stable_pred_idx]
                    feedback = FEEDBACK[label]

                    confidence = probs[stable_pred_idx]

                    frame = draw_korean_text(
                        frame,
                        f"판정: {LABEL_KR[label]}",
                        (30, 30),
                        font_size=28
                    )

                    frame = draw_korean_text(
                        frame,
                        f"피드백: {feedback}",
                        (30, 75),
                        font_size=26
                    )

                    # 주요 feature도 화면에 표시
                    frame = draw_korean_text(
                        frame,
                        f"무릎각도 L/R: {features['left_knee_angle']:.1f} / {features['right_knee_angle']:.1f}",
                        (30, 120),
                        font_size=22
                    )

                    frame = draw_korean_text(
                        frame,
                        f"상체기울기: {features['torso_angle']:.1f}",
                        (30, 155),
                        font_size=22
                    )

                else:
                    frame = draw_korean_text(
                        frame,
                        "관절 좌표를 안정적으로 추출하지 못했습니다.",
                        (30, 30),
                        font_size=26
                    )

            else:
                frame = draw_korean_text(
                    frame,
                    feedback,
                    (30, 30),
                    font_size=26
                )

            # FPS 표시
            current_time = time.time()
            fps = 1 / (current_time - prev_time)
            prev_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (30, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            display_frame = cv2.resize(frame, None, fx=1.5, fy=1.5)
            cv2.imshow("Lunge Realtime Feedback", display_frame)

            key = cv2.waitKey(1) & 0xFF

            # ESC 또는 q 종료
            if key == 27 or key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
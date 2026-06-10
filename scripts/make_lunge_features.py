import json
import csv
import math
from pathlib import Path

LABEL_DIR = Path("data/raw/extracted_labels")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FOLDER_NAME = "맨몸운동_04"
OUTPUT_CSV = OUTPUT_DIR / "lunge_features.csv"


def read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError:
        with open(path, "r", encoding="cp949") as f:
            return json.load(f)


def get_point(pts, name):
    p = pts.get(name)
    if p is None:
        return None

    try:
        return [
            float(p.get("x", 0)),
            float(p.get("y", 0)),
            float(p.get("z", 0)),
        ]
    except Exception:
        return None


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
    b를 중심으로 a-b-c 각도 계산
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
    Neck-Waist 선이 수직축에서 얼마나 기울었는지 계산.
    y축을 수직 방향으로 보고 x-z 평면 이동량을 이용함.
    값이 클수록 상체가 기울어진 것으로 해석 가능.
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


def safe_value(v):
    if v is None:
        return ""
    return v


def extract_features_from_frame(pts):
    left_shoulder = get_point(pts, "Left Shoulder")
    right_shoulder = get_point(pts, "Right Shoulder")

    left_hip = get_point(pts, "Left Hip")
    right_hip = get_point(pts, "Right Hip")

    left_knee = get_point(pts, "Left Knee")
    right_knee = get_point(pts, "Right Knee")

    left_ankle = get_point(pts, "Left Ankle")
    right_ankle = get_point(pts, "Right Ankle")

    left_foot = get_point(pts, "Left Foot")
    right_foot = get_point(pts, "Right Foot")

    neck = get_point(pts, "Neck")
    waist = get_point(pts, "Waist")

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

    # 앞발 판단용: 좌우 발목 간 거리와 어느 쪽 다리가 더 앞으로/옆으로 나갔는지 볼 수 있게 원좌표도 일부 저장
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
        "left_ankle_x": left_ankle[0] if left_ankle else None,
        "right_ankle_x": right_ankle[0] if right_ankle else None,
        "left_ankle_y": left_ankle[1] if left_ankle else None,
        "right_ankle_y": right_ankle[1] if right_ankle else None,
        "left_foot_x": left_foot[0] if left_foot else None,
        "right_foot_x": right_foot[0] if right_foot else None,
    }

    return features


def is_target_file(path: Path):
    if TARGET_FOLDER_NAME not in path.parts:
        return False

    return path.name.lower().endswith("-3d.json")


def main():
    json_files = [
        p for p in LABEL_DIR.rglob("*.json")
        if is_target_file(p)
    ]

    print(f"런지 3D JSON 파일 수: {len(json_files)}")

    if not json_files:
        print("런지 JSON 파일을 찾지 못했습니다.")
        return

    header = [
        "file_path",
        "frame_idx",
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
        "left_ankle_x",
        "right_ankle_x",
        "left_ankle_y",
        "right_ankle_y",
        "left_foot_x",
        "right_foot_x",
    ]

    rows = []

    for json_path in json_files:
        try:
            data = read_json(json_path)
        except Exception as e:
            print(f"JSON 읽기 실패: {json_path} / {e}")
            continue

        frames = data.get("frames", [])

        for frame_idx, frame in enumerate(frames):
            pts = frame.get("pts")

            if not isinstance(pts, dict):
                continue

            features = extract_features_from_frame(pts)

            row = [
                str(json_path),
                frame_idx,
                safe_value(features["left_knee_angle"]),
                safe_value(features["right_knee_angle"]),
                safe_value(features["left_hip_angle"]),
                safe_value(features["right_hip_angle"]),
                safe_value(features["torso_angle"]),
                safe_value(features["left_knee_ankle_x_diff"]),
                safe_value(features["right_knee_ankle_x_diff"]),
                safe_value(features["hip_width"]),
                safe_value(features["knee_width"]),
                safe_value(features["ankle_width"]),
                safe_value(features["left_leg_length"]),
                safe_value(features["right_leg_length"]),
                safe_value(features["left_ankle_x"]),
                safe_value(features["right_ankle_x"]),
                safe_value(features["left_ankle_y"]),
                safe_value(features["right_ankle_y"]),
                safe_value(features["left_foot_x"]),
                safe_value(features["right_foot_x"]),
            ]

            rows.append(row)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print()
    print("feature CSV 생성 완료")
    print(f"저장 위치: {OUTPUT_CSV}")
    print(f"저장된 frame 수: {len(rows)}")


if __name__ == "__main__":
    main()
import json
import csv
from pathlib import Path

LABEL_DIR = Path("data/raw/extracted_labels")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 스텝 포워드 다이나믹 런지
TARGET_FOLDER_NAME = "맨몸운동_04"

# 3D 좌표만 사용할지 여부
USE_3D_ONLY = True

OUTPUT_CSV = OUTPUT_DIR / "lunge_keypoints.csv"


def read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError:
        with open(path, "r", encoding="cp949") as f:
            return json.load(f)


def is_target_lunge_file(path: Path):
    """
    파일 경로 안에 맨몸운동_04가 들어가면 런지 데이터로 판단
    """
    if TARGET_FOLDER_NAME not in path.parts:
        return False

    if USE_3D_ONLY:
        return path.name.lower().endswith("-3d.json")

    return path.name.lower().endswith(".json")


def flatten_pts(pts):
    """
    pts 데이터를 1차원 리스트로 변환
    """
    flat = []

    if isinstance(pts, dict):
        for key in sorted(pts.keys()):
            value = pts[key]

            if isinstance(value, dict):
                x = value.get("x", "")
                y = value.get("y", "")
                z = value.get("z", "")
                score = value.get("score", value.get("confidence", ""))
                flat.extend([x, y, z, score])

            elif isinstance(value, list):
                flat.extend(value)

            else:
                flat.append(value)

    elif isinstance(pts, list):
        for item in pts:
            if isinstance(item, dict):
                x = item.get("x", "")
                y = item.get("y", "")
                z = item.get("z", "")
                score = item.get("score", item.get("confidence", ""))
                flat.extend([x, y, z, score])

            elif isinstance(item, list):
                flat.extend(item)

            else:
                flat.append(item)

    return flat


def main():
    json_files = list(LABEL_DIR.rglob("*.json"))

    target_files = [
        p for p in json_files
        if is_target_lunge_file(p)
    ]

    print(f"전체 JSON 파일 수: {len(json_files)}")
    print(f"런지 JSON 파일 수: {len(target_files)}")

    if not target_files:
        print("런지 데이터를 찾지 못했습니다.")
        print("TARGET_FOLDER_NAME이 실제 폴더명과 맞는지 확인하세요.")
        return

    rows = []
    header = None

    for json_path in target_files:
        try:
            data = read_json(json_path)
        except Exception as e:
            print(f"JSON 읽기 실패: {json_path} / {e}")
            continue

        frames = data.get("frames", [])

        for frame_idx, frame in enumerate(frames):
            pts = frame.get("pts")

            if pts is None:
                continue

            flat = flatten_pts(pts)

            if header is None:
                header = (
                    ["file_path", "exercise", "frame_idx"]
                    + [f"kp_{i}" for i in range(len(flat))]
                )

            expected_len = len(header) - 3

            if len(flat) < expected_len:
                flat = flat + [""] * (expected_len - len(flat))
            elif len(flat) > expected_len:
                flat = flat[:expected_len]

            rows.append([str(json_path), "step_forward_dynamic_lunge", frame_idx] + flat)

    if not rows:
        print("저장할 데이터가 없습니다.")
        return

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print()
    print("CSV 생성 완료")
    print(f"저장 위치: {OUTPUT_CSV}")
    print(f"저장된 frame 수: {len(rows)}")


if __name__ == "__main__":
    main()
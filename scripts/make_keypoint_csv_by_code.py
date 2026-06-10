import json
import csv
from pathlib import Path
from collections import Counter

LABEL_DIR = Path("data/raw/extracted_labels")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 여기에 스쿼트로 확인된 코드를 넣으면 됨
# 예: SQUAT_CODES = {"D34-1", "D33-2"}
#
# 아직 스쿼트 코드가 뭔지 모르면 비워두기.
# 비워두면 전체 코드를 요약하고, 샘플 CSV를 생성함.
# =========================================================
SQUAT_CODES = set()

# 너무 큰 CSV 방지를 위해 처음에는 샘플 제한
MAX_FILES_PER_CODE = 20

# 3D 좌표 파일 우선 사용
USE_3D_ONLY = True


def read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError:
        with open(path, "r", encoding="cp949") as f:
            return json.load(f)


def get_action_code(path: Path):
    """
    예:
    D34-1-473-3d.json -> D34-1
    D34-1-473.json    -> D34-1
    """
    stem = path.stem

    # D34-1-473-3d 의 경우 stem은 D34-1-473-3d
    parts = stem.split("-")

    if len(parts) >= 2:
        return f"{parts[0]}-{parts[1]}"

    return parts[0]


def flatten_pts(pts):
    """
    pts 구조를 CSV에 넣기 좋게 1차원 리스트로 변환.
    AI Hub JSON 구조가 dict/list일 수 있어서 둘 다 대응.
    """

    flat = []

    if isinstance(pts, dict):
        # key 순서를 고정해야 컬럼이 일정함
        for key in sorted(pts.keys()):
            value = pts[key]

            if isinstance(value, dict):
                x = value.get("x", "")
                y = value.get("y", "")
                z = value.get("z", "")
                score = value.get("score", value.get("confidence", ""))
                flat.extend([x, y, z, score])

            elif isinstance(value, list):
                # 예: [x, y, z] 또는 [x, y]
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


def collect_json_files():
    json_files = list(LABEL_DIR.rglob("*.json"))

    if USE_3D_ONLY:
        json_files = [
            p for p in json_files
            if p.name.lower().endswith("-3d.json")
        ]

    return json_files


def summarize_codes(json_files):
    counter = Counter()

    for path in json_files:
        code = get_action_code(path)
        counter[code] += 1

    summary_path = OUTPUT_DIR / "action_code_summary.csv"

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["action_code", "file_count"])

        for code, count in counter.most_common():
            writer.writerow([code, count])

    print(f"운동 코드 요약 저장: {summary_path}")

    print("\n상위 action_code:")
    for code, count in counter.most_common(50):
        print(code, count)

    return counter


def make_csv(json_files, output_csv, target_codes=None, max_files_per_code=None):
    rows = []
    header = None
    code_file_count = Counter()

    for path in json_files:
        action_code = get_action_code(path)

        if target_codes and action_code not in target_codes:
            continue

        if max_files_per_code is not None:
            if code_file_count[action_code] >= max_files_per_code:
                continue

        try:
            data = read_json(path)
        except Exception as e:
            print(f"JSON 읽기 실패: {path} / {e}")
            continue

        frames = data.get("frames", [])

        if not frames:
            continue

        code_file_count[action_code] += 1

        for frame_idx, frame in enumerate(frames):
            pts = frame.get("pts")

            if pts is None:
                continue

            flat = flatten_pts(pts)

            if header is None:
                header = (
                    ["file_path", "action_code", "frame_idx"]
                    + [f"kp_{i}" for i in range(len(flat))]
                )

            # 길이가 다른 경우를 대비해서 header 길이에 맞춤
            expected_len = len(header) - 3

            if len(flat) < expected_len:
                flat = flat + [""] * (expected_len - len(flat))
            elif len(flat) > expected_len:
                flat = flat[:expected_len]

            rows.append([str(path), action_code, frame_idx] + flat)

    if not rows:
        print("CSV로 저장할 데이터가 없습니다.")
        return

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"\nCSV 저장 완료: {output_csv}")
    print(f"저장된 row 수: {len(rows)}")
    print(f"사용된 action_code 수: {len(code_file_count)}")

    print("\n코드별 사용 파일 수:")
    for code, count in code_file_count.most_common():
        print(code, count)


def main():
    print("라벨 폴더:", LABEL_DIR)

    json_files = collect_json_files()

    print(f"찾은 JSON 파일 수: {len(json_files)}")

    if not json_files:
        print("JSON 파일이 없습니다. data/raw/extracted_labels 경로를 확인하세요.")
        return

    summarize_codes(json_files)

    if SQUAT_CODES:
        print("\nSQUAT_CODES가 설정되어 있습니다.")
        print("스쿼트 코드:", SQUAT_CODES)

        output_csv = OUTPUT_DIR / "squat_keypoints.csv"

        make_csv(
            json_files=json_files,
            output_csv=output_csv,
            target_codes=SQUAT_CODES,
            max_files_per_code=None
        )

    else:
        print("\nSQUAT_CODES가 비어 있습니다.")
        print("우선 코드별 샘플 CSV를 생성합니다.")
        print("action_code_summary.csv를 보고 스쿼트 코드를 확인한 뒤 SQUAT_CODES에 넣으세요.")

        output_csv = OUTPUT_DIR / "sample_keypoints_by_code.csv"

        make_csv(
            json_files=json_files,
            output_csv=output_csv,
            target_codes=None,
            max_files_per_code=MAX_FILES_PER_CODE
        )


if __name__ == "__main__":
    main()
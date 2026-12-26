"""평가 스크립트들이 함께 쓰는 함수."""
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
VIDEOS = ROOT / "data" / "videos"
RESULTS = ROOT / "results"
CONDITIONS = {
    "single": "단일 객체 이동",
    "crossing": "두 객체 겹침",
    "pause": "객체 일시 정지",
    "lighting": "조명 변화",
}


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # 엑셀에서 한글이 깨지지 않게
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def load_truth(name):
    """{프레임: {객체 이름: (박스, 보이는 비율)}}"""
    truth = {}
    for r in read_csv(VIDEOS / f"{name}_truth.csv"):
        box = tuple(int(r[k]) for k in "xywh")
        truth.setdefault(int(r["frame"]), {})[r["object"]] = (box, float(r["visible"]))
    return truth


def load_events(name):
    return [(int(r["event"]), int(r["start"]), int(r["end"]), r["note"])
            for r in read_csv(VIDEOS / f"{name}_events.csv")]


def frames(name):
    capture = cv2.VideoCapture(str(VIDEOS / f"{name}.mp4"))
    if not capture.isOpened():
        raise SystemExit("영상이 없습니다. 먼저 python evaluation/make_videos.py 를 실행하세요.")
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame
    capture.release()


def detect_all(job):
    """(영상 이름, 학습률) -> 프레임별 검출 박스 목록. 병렬 실행용."""
    from detector import MotionDetector
    name, lr = job
    detector = MotionDetector(learning_rate=lr)
    return [detector.detect(frame)[0] for frame in frames(name)]

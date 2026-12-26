"""배경 학습률 실험: 학습률 4가지가 정지 물체, 조명 변화, 움직이는 물체에 주는 영향.

    python evaluation/background_experiment.py
"""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from common import RESULTS, detect_all, frames, load_events, load_truth, markdown_table, write_csv
from detector import MotionDetector
from evaluate import evaluate, summarize
from make_videos import make_background

RATES = [0.0005, 0.002, 0.01, 0.05]


def measure(rate):
    """한 학습률에 대한 측정값 한 줄."""
    truth = load_truth("pause")
    detector = MotionDetector(learning_rate=rate)
    coverage = {}
    for f, frame in enumerate(frames("pause")):
        mask = detector.detect(frame)[1]
        for box, vis in truth.get(f, {}).values():
            if vis > 0.99:
                x, y, w, h = box
                coverage[f] = np.count_nonzero(mask[y:y + h, x:x + w]) / (w * h)
    # 정지 시작(이벤트 시작 + 38) 후 전경 비율이 정지 직전의 절반 아래로 처음 떨어질 때까지
    vanish = []
    for _, start, _, _ in load_events("pause"):
        stop = start + 38
        base = np.mean([coverage[f] for f in range(stop - 8, stop)])
        gone = next((i for i in range(90) if coverage[stop + i] < base / 2), None)
        vanish.append(gone)

    pause = summarize(evaluate("pause", detect_all(("pause", rate))))
    light = summarize(evaluate("lighting", detect_all(("lighting", rate))))
    single = summarize(evaluate("single", detect_all(("single", rate))))
    seen = [v for v in vanish if v is not None]
    vanish_text = f"{np.mean(seen):.0f}프레임" if len(seen) == len(vanish) else \
        f"90프레임 안에 {len(seen)}/{len(vanish)}회만 사라짐"
    return [rate, vanish_text, f"{single['keep']:.1f}%", f"{pause['failed']}/5", f"{light['failed']}/5"]


def flooded_frames(job):
    """사람 없이 밝기만 바뀔 때, 화면의 30% 이상이 전경으로 잘못 잡힌 프레임 수.

    MOG2는 겪었던 밝기를 기억하므로 변화마다 새 모델로 따로 잰다.
    """
    rate, before, after, ramp, shadows = job
    rng = np.random.default_rng(0)
    background = make_background(rng)
    detector = MotionDetector(learning_rate=rate)
    detector.mog2.setDetectShadows(shadows)
    count = 0
    for i in range(60 + ramp + 300):  # 60프레임 적응 → 변화 → 10초 관찰
        gain = before + (after - before) * np.clip((i - 59) / ramp, 0, 1)
        frame = background * gain + rng.normal(0, 3, (*background.shape[:2], 1))
        mask = detector.detect(np.clip(frame, 0, 255).astype(np.uint8))[1]
        count += i >= 60 and np.count_nonzero(mask) > 0.3 * mask.size
    return count


def mask_gallery():
    """같은 순간의 마스크를 학습률별로 나란히 저장한다."""
    pause_start = load_events("pause")[1][1]
    light_start = load_events("lighting")[0][1]
    shots = [("single", 60, "moving"), ("pause", pause_start + 38 + 60, "stopped 2s"),
             ("lighting", light_start + 30 + 20, "20f after light jump")]
    rows = []
    for name, target, label in shots:
        detectors = [MotionDetector(learning_rate=r) for r in RATES]
        for f, frame in enumerate(frames(name)):
            masks = [d.detect(frame)[1] for d in detectors]
            if f == target:
                break
        cells = [frame.copy()] + [cv2.cvtColor(m, cv2.COLOR_GRAY2BGR) for m in masks]
        for cell, text in zip(cells, [label] + [f"lr={r}" for r in RATES]):
            cv2.putText(cell, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(cell, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(cell, (0, 0), (639, 359), (120, 120, 120), 2)
        rows.append(np.hstack([cv2.resize(c, (384, 216)) for c in cells]))
    (RESULTS.parent / "docs").mkdir(exist_ok=True)
    cv2.imwrite(str(RESULTS.parent / "docs" / "learning_rate_masks.png"), np.vstack(rows))


def main():
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(measure, RATES))
        changes = [("밝아짐 즉시", 1.0, 1.35, 1, True), ("밝아짐 0.5초", 1.0, 1.35, 15, True),
                   ("밝아짐 3초", 1.0, 1.35, 90, True), ("밝아짐 10초", 1.0, 1.35, 300, True),
                   ("어두워짐 즉시", 1.0, 0.7, 1, True),
                   ("어두워짐 즉시(그림자 판별 끔)", 1.0, 0.7, 1, False)]
        jobs = [(r, *c[1:]) for r in RATES for c in changes]
        counts = list(pool.map(flooded_frames, jobs))
    header = ["학습률", "정지한 사람이 사라지기까지", "단일 이동 유지율", "정지 실패", "조명 실패"]
    write_csv(RESULTS / "background.csv", header, rows)
    text = "## 배경 학습률 실험\n\n" + markdown_table(header, rows)
    header = ["학습률"] + [c[0] for c in changes]
    k = len(changes)
    rows = [[r] + counts[i * k:(i + 1) * k] for i, r in enumerate(RATES)]
    write_csv(RESULTS / "lighting_recovery.csv", header, rows)
    text += "\n## 조명 변화 후 화면이 오검출로 덮인 프레임 수\n\n" + markdown_table(header, rows)
    (RESULTS / "background.md").write_text(text, encoding="utf-8")
    print(text)
    mask_gallery()


if __name__ == "__main__":
    main()

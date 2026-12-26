"""특징점 매칭 성능: 회전, 가림, 조명 등 조건별 매칭률.

    python evaluation/feature_benchmark.py

매칭률 = 매칭된 특징점 수 / 추출된 특징점 수(등록 이미지에서).
'매칭된 특징점'은 비율 검사를 통과하고, 실제 변환에 비춰 위치도 5픽셀 안으로 맞는 것만 센다.
"""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from common import RESULTS, ROOT, frames, markdown_table, read_csv, VIDEOS, write_csv
from feature_matcher import FeatureMatcher

SIZE = 480  # 물체를 놓을 정사각형 화면


def place(target, matrix, background):
    scene = cv2.warpPerspective(target, matrix, (SIZE, SIZE), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(target.shape[:2], 255, np.uint8), matrix, (SIZE, SIZE)) > 127
    out = background.copy()
    out[mask] = scene[mask]
    return out


def flat_rotation(shape, angle):
    """카메라를 향한 채 시계처럼 도는 회전(평면 회전)."""
    h, w = shape
    m = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), [0, 0, 1]])
    return np.array([[1, 0, SIZE / 2 - w / 2], [0, 1, SIZE / 2 - h / 2], [0, 0, 1]]) @ m


def turn_rotation(shape, angle, focal=800):
    """세로축을 중심으로 옆으로 돌아서는 회전(시점 변화)."""
    h, w = shape
    a = np.radians(angle)
    # 평면 위의 점 (x, y, 0)을 회전시킨 뒤 focal 거리만큼 떨어진 카메라로 투영한다
    to_center = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]], float)
    project = np.array([[focal * np.cos(a), 0, 0], [0, focal, 0], [np.sin(a), 0, focal]])
    to_screen = np.array([[1, 0, SIZE / 2], [0, 1, SIZE / 2], [0, 0, 1]], float)
    return to_screen @ project @ to_center


def occlude(scene, shape, ratio, rng):
    """물체의 왼쪽부터 ratio만큼을 무늬 있는 판으로 덮는다."""
    h, w = shape
    x0, y0 = int(SIZE / 2 - w / 2), int(SIZE / 2 - h / 2)
    cover = cv2.resize(rng.integers(60, 200, (h // 10, w // 10, 3), dtype=np.uint8), (w, h))
    out = scene.copy()
    cols = int(round(w * ratio))
    out[y0:y0 + h, x0:x0 + cols] = cover[:, :cols]
    return out


def correct_matches(matcher, scene, matrix):
    """비율 검사를 통과한 매칭 중 실제 위치가 맞는 것의 수."""
    keypoints, good = matcher.good_matches(scene)
    if not good:
        return 0
    src = np.float32([matcher.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([keypoints[m.trainIdx].pt for m in good])
    expected = cv2.perspectiveTransform(src, matrix.astype(np.float64)).reshape(-1, 2)
    return int((np.linalg.norm(expected - dst, axis=1) < 5).sum())


def video_detection(method):
    """target_scene 영상에서 구간별 검출률."""
    states = read_csv(VIDEOS / "target_scene_truth.csv")
    matcher = FeatureMatcher(ROOT / "data" / "target.png", method)
    counts = {}
    for row, frame in zip(states, frames("target_scene")):
        total, hit = counts.get(row["state"], (0, 0))
        counts[row["state"]] = (total + 1, hit + matcher.match(frame).detected)
    return counts


def main():
    target = cv2.imread(str(ROOT / "data" / "target.png"))
    shape = target.shape[:2]
    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.normal(130, 60, (SIZE, SIZE, 3)).astype(np.float32), (0, 0), 3)
    background = np.clip(noise, 0, 255).astype(np.uint8)
    front = flat_rotation(shape, 0)

    cases = [("정면", front, None),
             ("30도 회전 (평면)", flat_rotation(shape, 30), None),
             ("60도 회전 (평면)", flat_rotation(shape, 60), None),
             ("30도 회전 (옆으로 돌아섬)", turn_rotation(shape, 30), None),
             ("60도 회전 (옆으로 돌아섬)", turn_rotation(shape, 60), None),
             ("75도 회전 (옆으로 돌아섬)", turn_rotation(shape, 75), None),
             ("30% 가림", front, lambda s: occlude(s, shape, 0.3, rng)),
             ("50% 가림", front, lambda s: occlude(s, shape, 0.5, rng)),
             ("80% 가림", front, lambda s: occlude(s, shape, 0.8, rng)),
             ("어두움 (밝기 30%)", front, lambda s: (s * 0.3).astype(np.uint8)),
             ("과다 노출 (밝기 220%)", front, lambda s: np.clip(s * 2.2, 0, 255).astype(np.uint8)),
             ("흔들림 (15px 모션 블러)", front, lambda s: cv2.blur(s, (15, 1)))]

    report, all_rows, images = [], [], []
    header = ["조건", "추출된 특징점 수", "매칭된 특징점 수", "매칭률", "TARGET DETECTED"]
    for method in ("orb", "sift"):
        matcher = FeatureMatcher(target, method)
        rows = []
        for label, matrix, change in cases:
            scene = place(target, matrix, background)
            if change:
                scene = change(scene)
            scene = np.clip(scene + np.random.default_rng(1).normal(0, 3, scene.shape), 0, 255).astype(np.uint8)
            if method == "orb":
                images.append(scene)
            matched, total = correct_matches(matcher, scene, matrix), len(matcher.keypoints)
            rows.append([label, total, matched, f"{100 * matched / total:.1f}%",
                         "O" if matcher.match(scene).detected else "X"])
        report += [f"## {method.upper()} 매칭 성능\n", markdown_table(header, rows)]
        all_rows += [[method.upper()] + r for r in rows]
    write_csv(RESULTS / "feature_matching.csv", ["방법"] + header, all_rows)

    small = [cv2.resize(i, (240, 240)) for i in images]
    cv2.imwrite(str(ROOT / "docs" / "feature_conditions.png"),
                np.vstack([np.hstack(small[k:k + 6]) for k in range(0, 12, 6)]))

    with ProcessPoolExecutor(2) as pool:
        results = dict(zip(("orb", "sift"), pool.map(video_detection, ("orb", "sift"))))
    rows = [[state, total] + [f"{results[m][state][1]} ({100 * results[m][state][1] / total:.0f}%)"
                              for m in ("orb", "sift")]
            for state, (total, _) in results["orb"].items()]
    header = ["구간", "프레임 수", "ORB 검출", "SIFT 검출"]
    report += ["## target_scene.mp4 구간별 검출\n", markdown_table(header, rows)]
    write_csv(RESULTS / "target_video.csv", header, rows)
    text = "\n".join(report)
    (RESULTS / "features.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    (ROOT / "docs").mkdir(exist_ok=True)
    main()

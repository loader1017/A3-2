"""핵심 동작 테스트. 실행: python -m pytest -q"""
import ast
import csv
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assignment import greedy_assignment, hungarian_assignment
from detector import LEARNING_RATES, MotionDetector
from feature_matcher import FeatureMatcher
from main import App, parse_args, run
from tracker import Tracker, iou
from zone import IntrusionZone


# ---------- 배정 알고리즘 ----------
def test_hungarian_is_optimal_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n, m = rng.integers(1, 7, 2)
        cost = rng.integers(0, 20, (n, m)).astype(float)
        small, wide = (cost, True) if n <= m else (cost.T, False)
        best = min(sum(small[i, c] for i, c in enumerate(p))
                   for p in itertools.permutations(range(small.shape[1]), small.shape[0]))
        pairs = hungarian_assignment(cost)
        assert len(pairs) == min(n, m)
        assert len({r for r, _ in pairs}) == len({c for _, c in pairs}) == len(pairs)
        assert sum(cost[p] for p in pairs) == pytest.approx(best)


def test_greedy_can_be_worse_than_hungarian():
    cost = np.array([[1.0, 2.0], [1.5, 100.0]])
    assert greedy_assignment(cost) == [(0, 0), (1, 1)]       # 합 101
    assert hungarian_assignment(cost) == [(0, 1), (1, 0)]    # 합 3.5


def test_empty_cost():
    assert greedy_assignment(np.zeros((0, 3))) == hungarian_assignment(np.zeros((0, 3))) == []


# ---------- 추적기 ----------
def test_id_is_kept_while_moving_and_trail_is_stored():
    tracker = Tracker()
    for i in range(20):
        tracker.update([(10 * i, 50, 40, 100)])
    assert list(tracker.tracks) == [1]
    assert len(tracker.tracks[1].trail) == 20


def test_new_object_gets_new_id_and_old_id_is_deleted():
    tracker = Tracker(max_missed=3)
    tracker.update([(0, 0, 40, 100)])
    tracker.update([(0, 0, 40, 100), (400, 0, 40, 100)])
    assert set(tracker.tracks) == {1, 2}
    for _ in range(3):
        tracker.update([(400, 0, 40, 100)])
    assert 1 in tracker.tracks        # 3프레임까지는 기다린다
    tracker.update([(400, 0, 40, 100)])
    assert set(tracker.tracks) == {2}
    tracker.update([(0, 0, 40, 100), (400, 0, 40, 100)])
    assert set(tracker.tracks) == {2, 3}  # 삭제된 번호는 다시 쓰지 않는다


def test_far_jump_is_not_same_object():
    tracker = Tracker(max_distance=50)
    tracker.update([(0, 0, 40, 40)])
    tracker.update([(300, 0, 40, 40)])
    assert set(tracker.tracks) == {1, 2}


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 10, 10), (20, 0, 10, 10)) == 0


@pytest.mark.parametrize("metric", ["centroid", "iou"])
@pytest.mark.parametrize("assignment", ["greedy", "hungarian"])
def test_kalman_predicts_through_gap(metric, assignment):
    tracker = Tracker(metric=metric, assignment=assignment, use_kalman=True)
    for i in range(20):
        tracker.update([(10 * i, 50, 40, 100)])
    for _ in range(8):
        tracker.update([])
    tracker.update([(10 * 28, 50, 40, 100)])
    assert tracker.tracks[1].missed == 0 and len(tracker.tracks) == 1


# ---------- 움직임 감지 ----------
@pytest.mark.parametrize("method", ["mog2", "absdiff"])
def test_detector_finds_big_motion_and_ignores_small(method):
    detector = MotionDetector(method)
    background = np.full((240, 320, 3), 100, np.uint8)
    for _ in range(20):
        boxes, _ = detector.detect(background)
    assert boxes == []
    frame = background.copy()
    cv2.rectangle(frame, (100, 60), (149, 159), (250, 250, 250), -1)
    cv2.rectangle(frame, (250, 200), (257, 207), (250, 250, 250), -1)  # 작은 움직임
    boxes, _ = detector.detect(frame)
    assert len(boxes) == 1
    assert iou(boxes[0], (100, 60, 50, 100)) > 0.8


# ---------- 특징점 매칭 ----------
@pytest.mark.parametrize("method", ["orb", "sift"])
def test_target_found_only_when_present(method):
    target = cv2.imread(str(ROOT / "data" / "target.png"))
    matcher = FeatureMatcher(target, method)
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (400, 600, 3), dtype=np.uint8), (0, 0), 3)
    assert not matcher.match(scene).detected
    scene[50:350, 200:420] = target
    result = matcher.match(scene)
    assert result.detected
    assert np.allclose(result.corners[0], (200, 50), atol=5)
    assert not matcher.match(np.zeros((100, 100, 3), np.uint8)).detected


# ---------- 침입 구역 ----------
def test_zone_mouse_drag_alert_and_log(tmp_path):
    zone = IntrusionZone(tmp_path / "log.csv")
    zone.on_mouse(cv2.EVENT_LBUTTONDOWN, 200, 200)  # 오른쪽 아래에서 왼쪽 위로 끌어도 된다
    zone.on_mouse(cv2.EVENT_MOUSEMOVE, 150, 150)
    zone.on_mouse(cv2.EVENT_LBUTTONUP, 100, 100)
    assert zone.rect == (100, 100, 100, 100)
    tracker = Tracker()
    alerts = []
    for i, x in enumerate((0, 60, 120, 140, 200)):
        tracker.update([(x, 130, 20, 20)])
        alerts.append(zone.update(tracker.visible_tracks(), i))
    assert alerts == [[], [], [1], [1], []]
    with open(tmp_path / "log.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["frame"], r["id"]) for r in rows] == [("2", "1")]  # 들어온 순간 한 번만


def test_zone_does_not_log_again_after_short_occlusion(tmp_path):
    zone = IntrusionZone(tmp_path / "log.csv", rect=(0, 0, 200, 200))
    tracker = Tracker()
    for i, boxes in enumerate(([(50, 50, 20, 20)], [], [], [(50, 50, 20, 20)])):
        tracker.update(boxes)
        zone.update(list(tracker.tracks.values()), i)
    assert len((tmp_path / "log.csv").read_text(encoding="utf-8").splitlines()) == 2  # 제목 + 1줄


# ---------- 앱 ----------
def make_app(tmp_path):
    return App(MotionDetector(), Tracker(), IntrusionZone(tmp_path / "z.csv"),
               snapshot_dir=tmp_path / "snap")


def test_keys(tmp_path):
    app = make_app(tmp_path)
    frame = np.zeros((120, 160, 3), np.uint8)
    app.process(frame)
    view = app.draw(frame)
    app.handle_key(ord("s"), view)
    assert len(list((tmp_path / "snap").glob("*.png"))) == 1
    app.handle_key(ord("p"), view)
    assert app.paused
    app.handle_key(ord("p"), view)
    assert not app.paused
    app.handle_key(ord("3"), view)
    assert app.detector.learning_rate == LEARNING_RATES[2]
    app.handle_key(ord("q"), view)
    assert not app.running


def test_run_on_video_file_and_write_output(tmp_path):
    capture = cv2.VideoCapture(str(ROOT / "data" / "videos" / "single.mp4"))
    app = make_app(tmp_path)
    run(capture, app, display=False, writer_path=tmp_path / "out.mp4", max_frames=60)
    assert app.frame_index == 59
    assert app.fps.fps > 0
    assert len(app.tracker.visible_tracks()) == 1
    assert cv2.VideoCapture(str(tmp_path / "out.mp4")).read()[0]


def test_zone_argument():
    assert parse_args(["--zone", "1,2,3,4"]).zone == (1, 2, 3, 4)
    with pytest.raises(SystemExit):
        parse_args(["--zone", "1,2,3"])


# ---------- 제약 사항 ----------
def test_no_forbidden_libraries():
    """딥러닝 모델, cv2.dnn, MediaPipe, scipy를 쓰지 않는다."""
    standard = {"argparse", "ast", "collections", "concurrent", "csv", "dataclasses", "datetime",
                "itertools", "pathlib", "sys", "time"}
    allowed = {"cv2", "numpy", "pytest"} | standard
    files = [p for p in ROOT.rglob("*.py") if not {".venv", "venv"} & set(p.parts)]
    local = {p.stem for p in files}
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module]
            else:
                names = []
                if isinstance(node, ast.Attribute):
                    assert node.attr != "dnn", path
            for name in names:
                assert name.split(".")[0] in allowed | local, f"{path}: {name}"

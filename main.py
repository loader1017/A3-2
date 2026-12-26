"""실시간 영상 분석 앱: 움직임 감지 + ID 추적 + 등록 물체 인식 + 침입 감지.

예) python main.py --source 0
    python main.py --source data/videos/crossing.mp4
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from detector import LEARNING_RATES, MotionDetector
from feature_matcher import FeatureMatcher
from tracker import Tracker
from zone import IntrusionZone

WINDOW = "Motion Tracker"
GREEN, RED, YELLOW, WHITE = (0, 255, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(image, text, pos, scale=0.5, color=WHITE, thickness=1):
    """어떤 배경에서도 읽히도록 검은 테두리를 깔고 글자를 쓴다."""
    for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):  # 굵기를 바꾸면 글자 폭도 달라져서 위치만 옮긴다
        cv2.putText(image, text, (pos[0] + dx, pos[1] + dy), FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(image, text, pos, FONT, scale, color, thickness, cv2.LINE_AA)


class FpsMeter:
    """프레임 간격의 이동 평균으로 FPS를 계산한다(순간값은 심하게 흔들리므로)."""

    def __init__(self):
        self.last = None
        self.interval = None

    def tick(self):
        now = time.perf_counter()
        if self.last is not None:
            dt = now - self.last
            self.interval = dt if self.interval is None else 0.9 * self.interval + 0.1 * dt
        self.last = now

    def reset(self):
        self.last = None

    @property
    def fps(self):
        return 1.0 / self.interval if self.interval else 0.0


class App:
    """한 프레임 처리(process), 그리기(draw), 키 입력(handle_key)을 담당한다."""

    def __init__(self, detector, tracker, zone, matcher=None, snapshot_dir="snapshots"):
        self.detector = detector
        self.tracker = tracker
        self.zone = zone
        self.matcher = matcher
        self.snapshot_dir = Path(snapshot_dir)
        self.fps = FpsMeter()
        self.frame_index = -1
        self.paused = False
        self.step = False
        self.running = True
        self.show_mask = False
        self.match = None
        self.intruders = []
        self.mask = None

    def process(self, frame):
        self.frame_index += 1
        boxes, self.mask = self.detector.detect(frame)
        self.tracker.update(boxes)
        self.intruders = self.zone.update(list(self.tracker.tracks.values()), self.frame_index)
        self.match = self.matcher.match(frame) if self.matcher else None
        self.fps.tick()

    def draw(self, frame):
        view = frame.copy()
        for track in self.tracker.visible_tracks():
            points = np.int32(track.trail).reshape(-1, 1, 2)
            cv2.polylines(view, [points], False, RED, 2, cv2.LINE_AA)
            cx, cy = map(int, track.center)
            cv2.circle(view, (cx, cy), 4, RED, -1)
            x, y, w, h = track.box
            cv2.rectangle(view, (x, y), (x + w, y + h), GREEN, 2)
            put_text(view, f"ID:{track.id}", (x, max(y - 6, 14)), color=GREEN)

        rect = self.zone.preview()
        if rect:
            x, y, w, h = rect
            cv2.rectangle(view, (x, y), (x + w, y + h), RED if self.intruders else YELLOW, 2)
            put_text(view, "ZONE", (x + 4, y + 16), color=YELLOW)
        if self.intruders:
            ids = ", ".join(map(str, self.intruders))
            put_text(view, f"WARNING: INTRUSION (ID {ids})", (10, 64), 0.6, RED, 2)

        if self.match and self.match.detected:
            corners = self.match.corners.astype(np.int32)
            cv2.polylines(view, [corners.reshape(-1, 1, 2)], True, YELLOW, 2, cv2.LINE_AA)
            for px, py in self.match.points:
                cv2.circle(view, (int(px), int(py)), 2, YELLOW, -1)
            x, y = corners.min(axis=0)
            put_text(view, "Target Found", (max(int(x), 0), max(int(y) - 6, 14)), color=YELLOW)
            put_text(view, "TARGET DETECTED", (10, view.shape[0] - 34), 0.8, RED, 2)

        put_text(view, f"FPS: {self.fps.fps:.1f}", (10, 22), 0.6, GREEN, 2)
        put_text(view, f"frame {self.frame_index}  lr {self.detector.learning_rate}", (10, 42), 0.45)
        put_text(view, "q quit | s save | p pause | n step | m mask | 1-3 lr | drag zone | c clear",
                 (10, view.shape[0] - 10), 0.42)
        if self.paused:
            put_text(view, "PAUSED", (view.shape[1] - 100, 24), 0.7, YELLOW, 2)
        return view

    def handle_key(self, key, view):
        if key == ord("q"):
            self.running = False
        elif key == ord("s"):
            self.save_snapshot(view)
        elif key == ord("p"):
            self.paused = not self.paused
            self.fps.reset()  # 멈춰 있던 시간이 FPS에 섞이지 않게 한다
        elif key == ord("n") and self.paused:
            self.step = True
            self.fps.reset()
        elif key == ord("m"):
            self.show_mask = not self.show_mask
        elif key == ord("c"):
            self.zone.clear()
            self.intruders = []
        elif key in (ord("1"), ord("2"), ord("3")):
            self.detector.learning_rate = LEARNING_RATES[key - ord("1")]

    def save_snapshot(self, view):
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = self.snapshot_dir / f"frame{self.frame_index:05d}_{stamp}.png"
        if cv2.imwrite(str(path), view):
            print(f"스냅샷 저장: {path}")
        else:
            print(f"스냅샷 저장 실패: {path}")
        return path


def run(capture, app, display=True, writer_path=None, max_frames=None, realtime=False):
    """영상을 끝까지(또는 q를 누를 때까지) 처리한다."""
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if not 1 <= source_fps <= 240:
        source_fps = 30.0
    writer = None
    if display:
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, app.zone.on_mouse)

    frame = view = None
    while app.running:
        started = time.perf_counter()
        if not app.paused or app.step or frame is None:
            ok, new_frame = capture.read()
            if not ok:
                break
            frame = new_frame
            app.step = False
            app.process(frame)
            view = app.draw(frame)
            if writer_path:
                if writer is None:
                    Path(writer_path).parent.mkdir(parents=True, exist_ok=True)
                    size = (view.shape[1], view.shape[0])
                    writer = cv2.VideoWriter(
                        str(writer_path), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, size)
                    if not writer.isOpened():
                        raise SystemExit(f"출력 영상을 만들 수 없습니다: {writer_path}")
                writer.write(view)
            if max_frames and app.frame_index + 1 >= max_frames:
                break
        else:
            view = app.draw(frame)  # 일시정지 중에도 구역을 그릴 수 있게 다시 그린다

        if display:
            cv2.imshow(WINDOW, view)
            if app.show_mask and app.mask is not None:
                cv2.imshow("Mask", app.mask)
            wait = 1
            if realtime or app.paused:  # 파일은 원래 속도로 재생한다
                wait = max(1, int((1 / source_fps - (time.perf_counter() - started)) * 1000))
            key = cv2.waitKey(wait) & 0xFF
            if key != 255:
                app.handle_key(key, view)

    if writer is not None:
        writer.release()
    if display:
        cv2.destroyAllWindows()


def parse_zone(text):
    try:
        x, y, w, h = map(int, text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("구역은 x,y,w,h 형식으로 입력하세요. 예) 250,100,140,200")
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("구역의 너비와 높이는 0보다 커야 합니다.")
    return (x, y, w, h)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="고전적 컴퓨터 비전 기반 움직임 추적 앱")
    p.add_argument("--source", default="0", help="웹캠 번호(0) 또는 비디오 파일 경로")
    p.add_argument("--detector", choices=["mog2", "absdiff"], default="mog2")
    p.add_argument("--lr", type=float, default=0.002, help="배경 학습률(0~1)")
    p.add_argument("--min-area", type=int, default=600, help="이보다 작은 움직임은 무시(픽셀)")
    p.add_argument("--metric", choices=["centroid", "iou"], default="centroid")
    p.add_argument("--assignment", choices=["greedy", "hungarian"], default="greedy")
    p.add_argument("--kalman", action="store_true", help="칼만 필터 예측을 매칭에 사용")
    p.add_argument("--max-distance", type=float, default=80)
    p.add_argument("--max-missed", type=int, default=30, help="ID를 유지할 미검출 프레임 수")
    p.add_argument("--target", default="data/target.png", help="등록할 물체 이미지")
    p.add_argument("--no-target", action="store_true", help="물체 인식 끄기")
    p.add_argument("--feature", choices=["orb", "sift"], default="orb")
    p.add_argument("--zone", type=parse_zone, help="침입 감지 구역 x,y,w,h")
    p.add_argument("--output", help="결과 영상을 저장할 mp4 경로")
    p.add_argument("--no-display", action="store_true", help="창 없이 실행")
    p.add_argument("--max-frames", type=int, help="이 프레임 수만 처리")
    args = p.parse_args(argv)
    if not 0 <= args.lr <= 1:
        p.error("--lr은 0과 1 사이여야 합니다.")
    return args


def main():
    args = parse_args()
    is_camera = args.source.isdigit()
    base = Path(__file__).resolve().parent
    target = Path(args.target)
    if not target.exists() and (base / target).exists():
        target = base / target

    try:
        matcher = None if args.no_target else FeatureMatcher(target, args.feature)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"{error}\n물체 인식 없이 실행하려면 --no-target 을 붙이세요.")

    app = App(
        MotionDetector(args.detector, args.lr, args.min_area),
        Tracker(args.metric, args.assignment, args.kalman, args.max_distance,
                max_missed=args.max_missed),
        IntrusionZone(rect=args.zone),
        matcher,
    )
    capture = cv2.VideoCapture(int(args.source) if is_camera else args.source)
    if not capture.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {args.source} (웹캠이면 카메라 권한을 확인하세요)")
    try:
        run(capture, app, not args.no_display, args.output, args.max_frames, realtime=not is_camera)
    finally:
        capture.release()
    print(f"처리한 프레임: {app.frame_index + 1}, 부여한 ID 수: {app.tracker.next_id - 1}")


if __name__ == "__main__":
    main()

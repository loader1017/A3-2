"""침입 감지 구역: 마우스로 사각형을 그리고, 객체 중심점이 들어오면 경고와 로그를 남긴다."""
import csv
from datetime import datetime
from pathlib import Path

import cv2


class IntrusionZone:
    def __init__(self, log_path="logs/intrusions.csv", rect=None):
        self.log_path = Path(log_path)
        self.rect = rect            # (x, y, w, h) 또는 None
        self.drag_start = None
        self.drag_now = None
        self.inside = set()         # 현재 구역 안에 있는 ID

    def on_mouse(self, event, x, y, flags=0, param=None):
        """cv2.setMouseCallback에 넘기는 함수. 누르고 끌고 놓으면 구역이 정해진다."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = self.drag_now = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start:
            self.drag_now = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            self.drag_now = (x, y)
            rect = self.preview()
            self.drag_start = self.drag_now = None
            if rect[2] >= 5 and rect[3] >= 5:  # 단순 클릭은 무시
                self.rect = rect
                self.inside.clear()

    def preview(self):
        """드래그 중이면 그리고 있는 사각형, 아니면 확정된 사각형."""
        if not self.drag_start:
            return self.rect
        (x1, y1), (x2, y2) = self.drag_start, self.drag_now
        return (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))

    def clear(self):
        self.rect = None
        self.inside.clear()

    def contains(self, point):
        if self.rect is None:
            return False
        x, y, w, h = self.rect
        return x <= point[0] <= x + w and y <= point[1] <= y + h

    def update(self, tracks, frame_index):
        """새로 들어온 ID만 로그에 남기고, 지금 구역 안에 있는 ID 목록을 돌려준다."""
        now_inside = {t.id: t.center for t in tracks if t.missed == 0 and self.contains(t.center)}
        for track_id in sorted(set(now_inside) - self.inside):
            self._log(frame_index, track_id, now_inside[track_id])
        # 구역 안에서 잠시 가려진 ID는 계속 안에 있는 것으로 본다(다시 보일 때 중복 기록 방지).
        hidden = {t.id for t in tracks if t.missed > 0 and t.id in self.inside}
        self.inside = set(now_inside) | hidden
        return sorted(now_inside)

    def _log(self, frame_index, track_id, center):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.log_path.exists()
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(["time", "frame", "id", "x", "y"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), frame_index, track_id,
                             round(center[0], 1), round(center[1], 1)])
        print(f"[경고] frame {frame_index}: ID {track_id} 침입")

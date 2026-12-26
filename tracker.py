"""객체 추적기: 프레임마다 들어오는 바운딩 박스에 ID를 부여하고 유지한다.

추적기는 영상을 보지 않는다. 오직 박스의 '위치'만 받는다.
그래서 겹침 상황에서 ID가 뒤바뀌며, 이것이 이 과제에서 관찰하려는 한계다.
"""
from collections import deque

import cv2
import numpy as np

from assignment import greedy_assignment, hungarian_assignment

INVALID_COST = 1e6  # 임계값을 넘어 매칭할 수 없는 쌍에 넣는 큰 비용


def box_center(box):
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def iou(a, b):
    """두 박스(x, y, w, h)의 교집합 넓이 / 합집합 넓이."""
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


class Track:
    """추적 중인 객체 하나."""

    def __init__(self, track_id, box, use_kalman, trail_length):
        self.id = track_id
        self.box = tuple(box)
        self.center = box_center(box)
        self.trail = deque([self.center], maxlen=trail_length)
        self.missed = 0      # 연속으로 검출되지 않은 프레임 수
        self.predicted = self.center
        self.kalman = self._create_kalman(self.center) if use_kalman else None

    @staticmethod
    def _create_kalman(center):
        """상태 [x, y, vx, vy], 관측 [x, y] 인 등속도 모델."""
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.diag([1, 1, 0.1, 0.1]).astype(np.float32)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 10
        kf.errorCovPost = np.diag([10, 10, 100, 100]).astype(np.float32)
        kf.statePost = np.array([[center[0]], [center[1]], [0], [0]], np.float32)
        return kf

    def predict(self):
        """이번 프레임에서 있을 위치. 칼만 필터가 없으면 마지막 위치를 그대로 쓴다."""
        if self.kalman is None:
            self.predicted = self.center
        else:
            state = self.kalman.predict()
            self.predicted = (float(state[0, 0]), float(state[1, 0]))
        return self.predicted

    def predicted_box(self):
        w, h = self.box[2], self.box[3]
        return (self.predicted[0] - w / 2.0, self.predicted[1] - h / 2.0, w, h)

    def update(self, box):
        self.box = tuple(box)
        self.center = box_center(box)
        self.trail.append(self.center)
        self.missed = 0
        if self.kalman is not None:
            self.kalman.correct(np.array([[self.center[0]], [self.center[1]]], np.float32))


class Tracker:
    """검출 박스를 기존 트랙과 짝지어 ID를 관리한다.

    metric       : "centroid"(중심점 거리) 또는 "iou"(박스 겹침 비율)
    assignment   : "greedy"(가까운 쌍부터) 또는 "hungarian"(전체 비용 최소)
    use_kalman   : True면 마지막 위치 대신 칼만 필터의 예측 위치로 매칭한다
    max_distance : centroid 방식에서 같은 객체로 인정하는 최대 거리(픽셀)
    min_iou      : iou 방식에서 같은 객체로 인정하는 최소 IoU
    max_missed   : 이 프레임 수를 넘겨 계속 안 보이면 ID를 삭제한다
    """

    def __init__(self, metric="centroid", assignment="greedy", use_kalman=False,
                 max_distance=80.0, min_iou=0.1, max_missed=30, trail_length=60):
        if metric not in ("centroid", "iou"):
            raise ValueError("metric은 centroid 또는 iou 여야 합니다.")
        if assignment not in ("greedy", "hungarian"):
            raise ValueError("assignment는 greedy 또는 hungarian 이어야 합니다.")
        self.metric = metric
        self.assign = greedy_assignment if assignment == "greedy" else hungarian_assignment
        self.use_kalman = use_kalman
        self.max_distance = max_distance
        self.min_iou = min_iou
        self.max_missed = max_missed
        self.trail_length = trail_length
        self.tracks = {}
        self.next_id = 1

    def update(self, boxes):
        """한 프레임의 검출 박스를 반영하고, 현재 살아 있는 트랙 목록을 돌려준다."""
        tracks = list(self.tracks.values())
        for track in tracks:
            track.predict()

        matched_tracks, matched_boxes = set(), set()
        if tracks and boxes:
            cost = self._cost_matrix(tracks, boxes)
            for t, b in self.assign(cost):
                if cost[t, b] >= INVALID_COST:
                    continue
                tracks[t].update(boxes[b])
                matched_tracks.add(t)
                matched_boxes.add(b)

        for t, track in enumerate(tracks):   # 이번에 안 보인 트랙: 오래되면 삭제
            if t not in matched_tracks:
                track.missed += 1
                if track.missed > self.max_missed:
                    del self.tracks[track.id]

        for b, box in enumerate(boxes):      # 짝이 없는 박스: 새 객체
            if b not in matched_boxes:
                self._add_track(box)

        return list(self.tracks.values())

    def visible_tracks(self):
        """이번 프레임에 실제로 검출된 트랙."""
        return [t for t in self.tracks.values() if t.missed == 0]

    def _add_track(self, box):
        self.tracks[self.next_id] = Track(self.next_id, box, self.use_kalman, self.trail_length)
        self.next_id += 1

    def _cost_matrix(self, tracks, boxes):
        if self.metric == "centroid":
            a = np.array([t.predicted for t in tracks])
            b = np.array([box_center(box) for box in boxes])
            cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            return np.where(cost > self.max_distance, INVALID_COST, cost)
        overlap = np.array([[iou(t.predicted_box(), box) for box in boxes] for t in tracks])
        return np.where(overlap < self.min_iou, INVALID_COST, 1.0 - overlap)

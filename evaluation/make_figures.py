"""README와 보고서에 넣을 실행 화면을 만든다. 앱(main.App)의 화면을 그대로 저장한다.

    python evaluation/make_figures.py
"""
import cv2
import numpy as np

from common import ROOT, frames
from detector import MotionDetector
from feature_matcher import FeatureMatcher
from main import App
from tracker import Tracker
from zone import IntrusionZone


class SilentZone(IntrusionZone):
    """그림을 만들 때는 로그 파일을 남기지 않는다."""

    def _log(self, *args):
        pass


def capture(name, wanted, zone=None, matcher=None, **tracker_options):
    app = App(MotionDetector(), Tracker(**tracker_options), SilentZone(rect=zone), matcher)
    views = []
    for i, frame in enumerate(frames(name)):
        app.process(frame)
        if i in wanted:
            views.append(app.draw(frame))
        if i == max(wanted):
            break
    return views


def save(name, rows, width=480):
    cells = [[cv2.resize(v, (width, width * 9 // 16), interpolation=cv2.INTER_AREA) for v in r] for r in rows]
    cv2.imwrite(str(ROOT / "docs" / name), np.vstack([np.hstack(r) for r in cells]))


def main():
    (ROOT / "docs").mkdir(exist_ok=True)
    passing, returning = (40, 57, 75), (205, 225, 245)
    save("crossing_basic.png", [capture("crossing", passing), capture("crossing", returning)])
    save("crossing_kalman.png", [capture("crossing", passing, use_kalman=True),
                                 capture("crossing", returning, use_kalman=True)])
    save("pause.png", [capture("pause", (90, 130, 175))])
    save("lighting.png", [capture("lighting", (40, 60, 140))])
    matcher = FeatureMatcher(ROOT / "data" / "target.png")
    save("features_demo.png", [capture("target_scene", (120, 300, 500), matcher=matcher)])
    save("zone.png", [capture("single", (30, 55, 74), zone=(250, 150, 140, 180))])


if __name__ == "__main__":
    main()

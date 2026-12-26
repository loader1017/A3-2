"""테스트 영상과 정답(ground truth)을 만든다.

직접 그린 사람 그림을 움직여 영상을 합성한다. 위치를 우리가 정하므로
프레임마다 '누가 어디에 있고 얼마나 가려졌는지'를 정확히 알 수 있다.

    python evaluation/make_videos.py
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 640, 360, 30
LEAD = 15  # 배경 모델이 준비될 수 있도록 앞에 두는 빈 프레임

# 옷 색(BGR): 상의, 하의
RED_SHIRT = ((50, 50, 200), (90, 60, 40))
BLUE_SHIRT = ((190, 110, 40), (50, 50, 55))
GREEN_SHIRT = ((60, 140, 50), (40, 50, 90))
CLOTHES = [RED_SHIRT, BLUE_SHIRT, GREEN_SHIRT]


def make_background(rng):
    """벽, 바닥, 창문, 벽돌 무늬가 있는 정지 배경."""
    bg = np.zeros((H, W, 3), np.float32)
    bg[:230] = (150, 160, 165)
    bg[230:] = (120, 125, 130)
    texture = cv2.GaussianBlur(rng.normal(0, 40, (H, W)).astype(np.float32), (0, 0), 3)
    bg += texture[..., None] * 1.5
    for y in range(20, 230, 30):
        cv2.line(bg, (0, y), (W, y), (135, 145, 150), 1)
    for x in (70, 270, 470):
        cv2.rectangle(bg, (x, 40), (x + 90, 110), (175, 165, 140), -1)
        cv2.rectangle(bg, (x, 40), (x + 90, 110), (90, 95, 100), 3)
    for x in range(-200, W + 200, 80):
        cv2.line(bg, (x, H), (W // 2 + (x - W // 2) // 2, 230), (105, 110, 115), 1)
    return np.clip(bg, 0, 255)


def draw_person(shape, x, foot_y, height, clothes, phase):
    """사람 한 명을 그린 (이미지, 마스크). phase는 걸음 동작의 위상."""
    image = np.zeros((*shape, 3), np.uint8)
    mask = np.zeros(shape, np.uint8)
    s = height / 130.0
    x, foot_y = int(round(x)), int(foot_y)
    hip, neck = int(foot_y - 60 * s), int(foot_y - 108 * s)
    shirt, pants = clothes
    swing = np.sin(phase) * 13 * s

    def both(draw):
        draw(image, None)
        draw(mask, 255)

    for sign in (-1, 1):
        foot = (int(x + sign * swing), foot_y)
        both(lambda im, c: cv2.line(im, (x + int(sign * 5 * s), hip), foot,
                                    c or pants, max(2, int(13 * s))))
        hand = (int(x - sign * swing * 0.9 + sign * 14 * s), hip)
        both(lambda im, c: cv2.line(im, (x + int(sign * 13 * s), neck + int(8 * s)), hand,
                                    c or tuple(int(v * 0.8) for v in shirt), max(2, int(8 * s))))
    both(lambda im, c: cv2.rectangle(im, (x - int(15 * s), neck), (x + int(15 * s), hip + 4),
                                     c or shirt, -1))
    for k in range(3):  # 상의 줄무늬
        y = neck + int((10 + 14 * k) * s)
        cv2.line(image, (x - int(15 * s), y), (x + int(15 * s), y),
                 tuple(min(255, int(v * 1.3) + 20) for v in shirt), 2)
    both(lambda im, c: cv2.circle(im, (x, neck - int(11 * s)), int(12 * s),
                                  c or (150, 175, 215), -1))
    cv2.ellipse(image, (x, neck - int(15 * s)), (int(12 * s), int(8 * s)), 0, 180, 360,
                (30, 35, 45), -1)
    return image, mask


class Scene:
    """영상 한 편을 만들면서 정답과 이벤트 목록을 함께 모은다."""

    def __init__(self, name, condition, seed):
        self.name, self.condition = name, condition
        self.rng = np.random.default_rng(seed)
        self.background = make_background(self.rng)
        self.path = ROOT / "data" / "videos" / f"{name}.mp4"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        if not self.writer.isOpened():
            raise SystemExit(f"영상을 만들 수 없습니다: {self.path}")
        self.frame = 0
        self.truth, self.events = [], []

    def add(self, people, gain=1.0, overlay=None):
        """people: 뒤에서 앞 순서로 (이름, x, 발 y, 키, 옷, 위상)."""
        pad = 100  # 화면 밖으로 나간 부분까지 그려서 '보이는 비율'을 계산한다
        canvas = self.background.copy()
        layers = []
        for name, x, foot, height, clothes, phase in people:
            image, mask = draw_person((H, W + 2 * pad), x + pad, foot, height, clothes, phase)
            layers.append((name, x, foot, height, image, mask))
        for _, x, foot, height, _, _ in layers:  # 발밑 그림자
            shadow = np.zeros((H, W), np.float32)
            cv2.ellipse(shadow, (int(x) + 12, int(foot)), (30, 7), 0, 0, 360, 1, -1)
            canvas *= (1 - 0.3 * cv2.GaussianBlur(shadow, (9, 9), 0))[..., None]
        for i, (name, *_, image, mask) in enumerate(layers):
            inside = mask[:, pad:pad + W] > 0
            canvas[inside] = image[:, pad:pad + W][inside]
            shown = inside.copy()
            for later in layers[i + 1:]:
                shown &= later[5][:, pad:pad + W] == 0
            total = np.count_nonzero(mask)
            ys, xs = np.nonzero(inside)
            if len(xs):
                self.truth.append([self.frame, name, xs.min(), ys.min(), np.ptp(xs) + 1,
                                   np.ptp(ys) + 1, round(np.count_nonzero(shown) / total, 3)])
        if overlay is not None:
            canvas = overlay(canvas)
        noise = self.rng.normal(0, 3, (H, W, 1))  # 카메라 센서 노이즈
        self.writer.write(np.clip(canvas * gain + noise, 0, 255).astype(np.uint8))
        self.frame += 1

    def event(self, start, note):
        self.events.append([len(self.events) + 1, start, self.frame - 1, note])

    def close(self):
        self.writer.release()
        base = self.path.with_suffix("")
        with open(f"{base}_truth.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "object", "x", "y", "w", "h", "visible"])
            w.writerows(self.truth)
        with open(f"{base}_events.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["event", "start", "end", "note"])
            w.writerows(self.events)
        print(f"{self.path.name}: {self.frame}프레임 ({self.frame / FPS:.1f}초), 이벤트 {len(self.events)}개")


def single_scene():
    """단일 객체 이동 10회: 한 사람이 화면을 가로지른다."""
    s = Scene("single", "단일 객체 이동", 1)
    for _ in range(LEAD):
        s.add([])
    for k in range(10):
        start, n = s.frame, 70 + 4 * (k % 4)  # 빠르기를 조금씩 바꾼다
        for i in range(n):
            t = i / (n - 1)
            x = -40 + (W + 80) * (t if k % 2 == 0 else 1 - t)
            s.add([("A", x, 300 + 6 * (k % 3), 130, CLOTHES[k % 3], i * 0.35)])
        s.event(start, "왼쪽→오른쪽" if k % 2 == 0 else "오른쪽→왼쪽")
        for _ in range(8):
            s.add([])
    s.close()


def crossing_scene():
    """두 객체 겹침 10회: 통과 6회 + 만났다가 되돌아가기 4회.

    '통과'와 '되돌아가기'는 겹치기 직전까지 움직임이 똑같다.
    """
    s = Scene("crossing", "두 객체 겹침", 2)
    for _ in range(LEAD):
        s.add([])
    kinds = ["pass", "pass", "return", "pass", "return", "pass", "return", "pass", "return", "pass"]
    left, right = 90.0, 550.0
    a_left, n = True, 84
    for k, kind in enumerate(kinds):
        start = s.frame
        for i in range(n):
            t = i / (n - 1)
            if kind == "pass":
                from_left = left + (right - left) * t
                from_right = right + (left - right) * t
            else:  # 가운데에서 거의 겹쳤다가 자기 자리로 돌아간다
                depth = 1 - abs(2 * t - 1)
                from_left = left + (314 - left) * depth
                from_right = right - (right - 326) * depth
            xa, xb = (from_left, from_right) if a_left else (from_right, from_left)
            a = ("A", xa, 306, 132, RED_SHIRT, s.frame * 0.35)
            b = ("B", xb, 300, 128, BLUE_SHIRT, s.frame * 0.35 + 1)
            s.add([b, a] if k % 2 == 0 else [a, b])  # 앞뒤 순서를 번갈아 바꾼다
        if kind == "pass":
            a_left = not a_left
        s.event(start, "통과" if kind == "pass" else "만났다가 되돌아감")
    s.close()


def pause_scene():
    """객체 일시 정지 5회: 걷다가 3초 멈춘 뒤 다시 걷는다. 나갔다가 다시 등장한다."""
    s = Scene("pause", "객체 일시 정지", 3)
    for _ in range(LEAD):
        s.add([])
    for k in range(5):
        start, phase = s.frame, 0.0
        stop_x = 220 + 50 * k
        path = [("walk", -40, stop_x, 38), ("stop", stop_x, stop_x, 90), ("walk", stop_x, W + 40, 38)]
        for mode, x0, x1, n in path:
            for i in range(n):
                x = x0 + (x1 - x0) * i / (n - 1)
                if mode == "walk":
                    phase += 0.35
                s.add([("A", x if k % 2 == 0 else W - x, 304, 130, RED_SHIRT, phase)])
        s.event(start, "3초 정지 후 재출발")
        for _ in range(6):
            s.add([])
    s.close()


def lighting_scene():
    """조명 변화 5회: 급변 3회, 0.5초에 걸친 변화 1회, 3초에 걸친 변화 1회."""
    s = Scene("lighting", "조명 변화", 4)
    for _ in range(LEAD):
        s.add([])
    changes = [(1.0, 1.35, 1), (1.35, 0.75, 1), (0.75, 1.0, 1), (1.0, 1.3, 15), (1.3, 0.9, 90)]
    n, step = 174, 0
    for g0, g1, ramp in changes:
        start = s.frame
        for i in range(n):
            gain = g0 + (g1 - g0) * np.clip((i - 30) / ramp, 0, 1)
            # 화면 안을 좌우로 계속 왕복한다
            t = (step % 200) / 100
            x = 80 + 480 * (t if t <= 1 else 2 - t)
            s.add([("A", x, 304, 130, GREEN_SHIRT, step * 0.35)], gain=gain)
            step += 1
        label = "급변(1프레임)" if ramp == 1 else f"점진({ramp / FPS:.1f}초)"
        s.event(start, f"밝기 {g0}→{g1} {label}")
    s.close()


def make_target():
    """등록할 물체: 무늬와 글자가 있는 책 표지."""
    rng = np.random.default_rng(7)
    img = np.full((300, 220, 3), (60, 45, 120), np.uint8)
    for _ in range(45):
        p = rng.integers([0, 60], [220, 230])
        color = tuple(int(c) for c in rng.integers(40, 255, 3))
        if rng.random() < 0.5:
            cv2.circle(img, tuple(map(int, p)), int(rng.integers(5, 18)), color, -1)
        else:
            q = p + rng.integers(8, 34, 2)
            cv2.rectangle(img, tuple(map(int, p)), tuple(map(int, q)), color, -1)
    cv2.rectangle(img, (0, 0), (220, 58), (235, 235, 235), -1)
    cv2.putText(img, "VISION", (14, 32), cv2.FONT_HERSHEY_DUPLEX, 1.1, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img, "classic methods", (16, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 240), (220, 300), (35, 35, 35), -1)
    cv2.putText(img, "A3-2 / 2026", (24, 278), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.rectangle(img, (2, 2), (217, 297), (250, 250, 250), 3)
    cv2.imwrite(str(ROOT / "data" / "target.png"), img)
    return img


def make_decoy():
    """등록하지 않은 다른 책. 잘못 알아보지 않는지 확인하는 용도."""
    rng = np.random.default_rng(99)
    img = np.full((300, 220, 3), (40, 110, 60), np.uint8)
    for _ in range(40):
        p = rng.integers([0, 0], [220, 300])
        q = rng.integers([0, 0], [220, 300])
        cv2.line(img, tuple(map(int, p)), tuple(map(int, q)),
                 tuple(int(c) for c in rng.integers(40, 255, 3)), int(rng.integers(2, 9)))
    cv2.putText(img, "OTHER", (30, 160), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return img


def paste(canvas, img, center, scale, angle):
    """물체를 회전/축소해서 화면에 붙인다."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += np.array(center) - (w / 2, h / 2)
    warped = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), m, (W, H)) > 127
    out = canvas.copy()
    out[mask] = warped[mask]
    return out


def target_scene(target):
    """등록 물체 시나리오: 없음 → 다른 책 → 등록한 책(이동, 회전, 사람에게 가림) → 없음."""
    s = Scene("target_scene", "등록 물체 인식", 5)
    decoy = make_decoy()
    states = []
    for i in range(600):
        overlay, state = None, "없음"
        if 60 <= i < 180:
            state = "다른 물체"
            overlay = lambda c, x=100 + (i - 60): paste(c, decoy, (x, 150), 0.6, 0)
        elif 200 <= i < 560:
            t = i - 200
            state = "이동" if t < 120 else "평면 회전" if t < 240 else "사람이 앞을 지나감"
            x = 120 + 2 * min(t, 120)
            angle = 90 * np.clip((t - 120) / 120, 0, 1)
            overlay = lambda c, x=x, a=angle: paste(c, target, (x, 150), 0.6, a)
        states.append([i, int(200 <= i < 560), state])

        if 440 <= i < 560:  # 책보다 앞에 사람을 그린다
            px = -40 + (W + 80) * (i - 440) / 119
            base = overlay

            def overlay(c, base=base, px=px, i=i):
                c = base(c)
                image, mask = draw_person((H, W + 200), px + 100, 330, 230, BLUE_SHIRT, i * 0.35)
                m = mask[:, 100:100 + W] > 0
                c[m] = image[:, 100:100 + W][m]
                return c
        s.add([], overlay=overlay)
    s.writer.release()
    with open(ROOT / "data" / "videos" / "target_scene_truth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "present", "state"])
        w.writerows(states)
    print(f"target_scene.mp4: {s.frame}프레임")


def main():
    single_scene()
    crossing_scene()
    pause_scene()
    lighting_scene()
    target_scene(make_target())


if __name__ == "__main__":
    sys.exit(main())

"""움직임 감지: 배경 차분 -> 모폴로지 -> 윤곽선 -> 면적 필터 -> 바운딩 박스."""
import cv2
import numpy as np

# 실행 중 1, 2, 3 키로 바꿔 볼 수 있는 배경 학습률
LEARNING_RATES = (0.0005, 0.002, 0.05)


class MotionDetector:
    """method="mog2"    : 픽셀마다 여러 개의 가우시안으로 배경을 모델링한다.
    method="absdiff" : 이동 평균 배경과의 차이(absdiff)를 직접 계산한다.

    learning_rate가 크면 배경이 빨리 갱신되고, 작으면 천천히 갱신된다.
    """

    def __init__(self, method="mog2", learning_rate=0.002, min_area=600, max_area_ratio=0.5,
                 diff_threshold=25):
        if method not in ("mog2", "absdiff"):
            raise ValueError("method는 mog2 또는 absdiff 여야 합니다.")
        self.method = method
        self.learning_rate = learning_rate
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.diff_threshold = diff_threshold
        self.background = None
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=25, detectShadows=True)
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def raw_mask(self, frame):
        """모폴로지 적용 전의 전경 마스크(0 또는 255)."""
        if self.method == "mog2":
            mask = self.mog2.apply(frame, learningRate=self.learning_rate)
            # MOG2는 그림자를 127로 표시한다. 200을 기준으로 잘라 그림자를 버린다.
            return cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]

        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.background is None:
            self.background = gray.astype(np.float32)
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.background))
        # 배경 = (1 - 학습률) * 배경 + 학습률 * 현재 프레임
        cv2.accumulateWeighted(gray, self.background, self.learning_rate)
        return cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)[1]

    def detect(self, frame):
        """(바운딩 박스 목록, 정리된 마스크)를 돌려준다."""
        mask = self.raw_mask(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)    # 작은 점 노이즈 제거
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)  # 구멍을 메워 한 덩어리로
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

        max_area = self.max_area_ratio * mask.size
        boxes = []
        for contour in contours:
            # 너무 작으면 노이즈, 화면 절반을 넘으면 조명 변화로 보고 버린다.
            if self.min_area <= cv2.contourArea(contour) <= max_area:
                boxes.append(cv2.boundingRect(contour))
        return boxes, mask

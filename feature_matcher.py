"""미리 등록한 물체 이미지 1장을 ORB/SIFT 특징점 매칭으로 영상에서 찾는다."""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class MatchResult:
    detected: bool = False
    frame_keypoints: int = 0      # 현재 프레임에서 추출된 특징점 수
    good_matches: int = 0         # 비율 검사를 통과한 매칭 수
    inliers: int = 0              # RANSAC까지 통과한(위치 관계가 맞는) 매칭 수
    corners: np.ndarray = None    # 프레임에서 찾은 물체의 네 꼭짓점
    points: list = field(default_factory=list)  # 맞은 특징점의 프레임 좌표


class FeatureMatcher:
    def __init__(self, target, method="orb", ratio=0.75, min_inliers=15):
        """target: 등록할 물체의 이미지 경로 또는 BGR 배열."""
        image = cv2.imread(str(target)) if not isinstance(target, np.ndarray) else target
        if image is None:
            raise FileNotFoundError(f"등록 이미지를 읽을 수 없습니다: {target}")
        if method == "orb":
            create = cv2.ORB_create
            norm = cv2.NORM_HAMMING      # ORB 기술자는 0/1 비트열이라 해밍 거리를 쓴다
        elif method == "sift":
            create = cv2.SIFT_create
            norm = cv2.NORM_L2           # SIFT 기술자는 실수 벡터라 유클리드 거리를 쓴다
        else:
            raise ValueError("method는 orb 또는 sift 여야 합니다.")
        # 프레임에는 등록 물체 말고도 특징점이 많다. 상한이 낮으면 정작 필요한 점이 밀려나므로 넉넉히 뽑는다.
        self.extractor = create(nfeatures=1000)
        self.frame_extractor = create(nfeatures=3000)
        self.method = method
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.matcher = cv2.BFMatcher(norm)
        self.shape = image.shape[:2]
        self.keypoints, self.descriptors = self._extract(self.extractor, image)
        if self.descriptors is None or len(self.keypoints) < min_inliers:
            raise ValueError("등록 이미지의 특징점이 너무 적습니다. 무늬가 많은 물체를 사용하세요.")

    @staticmethod
    def _extract(extractor, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return extractor.detectAndCompute(gray, None)

    def good_matches(self, frame):
        """(프레임 특징점, 비율 검사를 통과한 매칭 목록)"""
        keypoints, descriptors = self._extract(self.frame_extractor, frame)
        good = []
        if descriptors is None or len(keypoints) < 2:
            return keypoints, good
        # 비율 검사: 1등 후보가 2등보다 확실히 가까울 때만 믿는다.
        for pair in self.matcher.knnMatch(self.descriptors, descriptors, k=2):
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance:
                good.append(pair[0])
        return keypoints, good

    def match(self, frame):
        keypoints, good = self.good_matches(frame)
        result = MatchResult(frame_keypoints=len(keypoints), good_matches=len(good))
        if len(good) < 4:  # 호모그래피에는 최소 4쌍이 필요하다
            return result

        src = np.float32([self.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if homography is None:
            return result
        inlier_mask = inlier_mask.ravel().astype(bool)
        result.inliers = int(inlier_mask.sum())
        result.points = [tuple(p) for p in dst.reshape(-1, 2)[inlier_mask]]

        h, w = self.shape
        corners = cv2.perspectiveTransform(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), homography)
        # 뒤틀린 사각형이 나오면 우연히 맞은 것으로 보고 버린다.
        plausible = cv2.isContourConvex(corners.astype(np.int32)) and cv2.contourArea(corners) > 400
        if result.inliers >= self.min_inliers and plausible:
            result.detected = True
            result.corners = corners.reshape(-1, 2)
        return result

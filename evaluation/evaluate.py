"""추적 성능 측정: ID Switch, 추적 실패, 추적 유지율.

    python evaluation/evaluate.py

과제의 정의를 그대로 코드로 옮겼다.
- ID Switch : 겹침이 끝난 뒤 이전과 다른 ID가 5프레임 이상 유지됨
- 추적 실패 : 대상이 화면에 있는데 10프레임 이상 연속으로 ID가 없음
- 가림      : 50% 이상 가려진(또는 화면 밖인) 프레임은 추적 실패에서 제외
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import (CONDITIONS, RESULTS, detect_all, load_events, load_truth, markdown_table,
                    write_csv)
from assignment import hungarian_assignment
from tracker import Tracker, iou

SWITCH_FRAMES = 5
FAIL_FRAMES = 10
MIN_VISIBLE = 0.5
MATCH_IOU = 0.3  # 추적 박스와 정답 박스가 이만큼 겹치면 같은 대상으로 본다
DEFAULT_LR = 0.002


def ids_per_frame(boxes_by_frame, truth, tracker):
    """프레임마다 {정답 객체: 부여된 ID 또는 None}. 50% 이상 보이는 객체만 담는다."""
    result = []
    for f, boxes in enumerate(boxes_by_frame):
        tracker.update(boxes)
        tracks = tracker.visible_tracks()
        objects = {k: box for k, (box, vis) in truth.get(f, {}).items() if vis > MIN_VISIBLE}
        assigned = dict.fromkeys(objects)
        if tracks and objects:
            names = list(objects)
            overlap = np.array([[iou(objects[n], t.box) for t in tracks] for n in names])
            for r, c in hungarian_assignment(1 - overlap):
                if overlap[r, c] >= MATCH_IOU:
                    assigned[names[r]] = tracks[c].id
        result.append(assigned)
    return result


def is_overlapping(objects):
    """두 객체의 박스가 닿아 있는가. 닿아 있으면 검출이 한 덩어리가 되므로 ID 판정을 미룬다."""
    boxes = [box for box, _ in objects.values()]
    margin = 15  # 닫힘 연산이 가까운 두 덩어리를 붙이는 거리
    return any(a[0] - margin < b[0] + b[2] and b[0] - margin < a[0] + a[2]
               for i, a in enumerate(boxes) for b in boxes[i + 1:])


def score_event(ids, truth, start, end, reference):
    """이벤트 하나를 채점한다. reference는 이벤트 직전까지 쓰던 {객체: ID}이며 갱신된다."""
    names = sorted({n for f in range(start, end + 1) for n in truth.get(f, {})})
    first_id = dict(reference)
    switches = failures = kept = visible = occluded = 0
    for name in names:
        candidate, streak, missing = None, 0, 0
        for f in range(start, end + 1):
            if name in truth.get(f, {}) and name not in ids[f]:
                occluded += 1
            if name not in ids[f]:
                missing = 0
                continue
            visible += 1
            current = ids[f][name]
            if current is None:
                missing += 1
                failures += missing == FAIL_FRAMES  # 한 번 이어진 구간은 한 번만 센다
                continue
            missing = 0
            first_id.setdefault(name, current)
            kept += current == first_id[name]
            if is_overlapping(truth[f]):
                continue
            if name not in reference or current == reference[name]:
                reference[name] = current
                candidate, streak = None, 0
            else:
                streak = streak + 1 if current == candidate else 1
                candidate = current
                if streak == SWITCH_FRAMES:
                    switches += 1
                    reference[name] = current
                    candidate, streak = None, 0
    return dict(switches=switches, failures=failures, kept=kept, visible=visible, occluded=occluded)


def evaluate(name, boxes_by_frame, **tracker_options):
    truth, events = load_truth(name), load_events(name)
    ids = ids_per_frame(boxes_by_frame, truth, Tracker(**tracker_options))
    # single과 pause는 이벤트마다 사람이 나갔다 들어오므로 이벤트별로 새로 센다.
    continuous = name in ("crossing", "lighting")
    reference, scores = {}, []
    for number, start, end, note in events:
        if not continuous:
            reference = {}
        score = score_event(ids, truth, start, end, reference)
        scores.append(dict(event=number, start=start, end=end, note=note, **score))
    return scores


def summarize(scores):
    n = len(scores)
    switched = sum(s["switches"] > 0 for s in scores)
    failed = sum(s["failures"] > 0 for s in scores)
    keep = 100 * sum(s["kept"] for s in scores) / max(1, sum(s["visible"] for s in scores))
    return dict(n=n, switched=switched, failed=failed, keep=keep,
                object_switches=sum(s["switches"] for s in scores),
                fail_runs=sum(s["failures"] for s in scores),
                occluded=sum(s["occluded"] for s in scores))


def memo(score):
    parts = [score["note"]]
    if score["switches"]:
        parts.append(f"객체 {score['switches']}개의 ID가 바뀜")
    if score["failures"]:
        parts.append(f"10프레임 이상 미검출 {score['failures']}회")
    if score["occluded"]:
        parts.append(f"50% 이상 가려지거나 화면 밖인 {score['occluded']}프레임 제외")
    return ", ".join(parts)


def main():
    with ProcessPoolExecutor(4) as pool:
        detections = dict(zip(CONDITIONS, pool.map(detect_all, [(n, DEFAULT_LR) for n in CONDITIONS])))
    report = []

    # 1. 기본 설정(중심점 거리 + greedy)의 조건별 결과
    rows, log, template = [], [], []
    for name, label in CONDITIONS.items():
        scores = evaluate(name, detections[name])
        s = summarize(scores)
        rows.append([label, s["n"], f"{s['switched']} ({100 * s['switched'] / s['n']:.0f}%)",
                     f"{s['failed']} ({100 * s['failed'] / s['n']:.0f}%)", f"{s['keep']:.1f}%",
                     f"가림/화면 밖 제외 {s['occluded']}프레임"])
        for e in scores:
            span = f"{e['start']}-{e['end']}"
            log.append([f"{name}.mp4", label, span, e["switches"], e["failures"], memo(e)])
            template.append([f"{name}.mp4", label, span, "", "", ""])
    header = ["상황", "테스트 횟수", "ID Switch", "추적 실패", "추적 유지율", "비고"]
    report += ["## 조건별 추적 성능 (centroid + greedy, 학습률 0.002)\n", markdown_table(header, rows)]
    write_csv(RESULTS / "tracking_summary.csv", header, rows)
    log_header = ["영상명", "조건", "프레임 범위", "ID Switch 수", "실패 수", "관찰 메모"]
    write_csv(RESULTS / "event_log.csv", log_header, log)
    write_csv(RESULTS / "manual_log_template.csv", log_header, template)

    # 2. 매칭 방식 비교 (보너스 1, 3, 4)
    rows = []
    for metric in ("centroid", "iou"):
        for assignment in ("greedy", "hungarian"):
            for kalman in (False, True):
                row = [metric, assignment, "O" if kalman else "X"]
                for name in CONDITIONS:
                    s = summarize(evaluate(name, detections[name], metric=metric,
                                           assignment=assignment, use_kalman=kalman))
                    row += [f"{s['switched']}/{s['n']}", f"{s['keep']:.1f}%"]
                rows.append(row)
    header = ["거리 기준", "배정", "칼만"]
    for label in ("단일", "겹침", "정지", "조명"):
        header += [f"{label} ID Switch", f"{label} 유지율"]
    report += ["## 매칭 방식 비교\n", markdown_table(header, rows)]
    write_csv(RESULTS / "matching_comparison.csv", header, rows)

    # 3. 겹침을 규칙으로 풀어 보려는 시도: 통과와 되돌아가기를 나눠서 센다
    attempts = [("기본값 (거리 80, 유지 30)", {})]
    attempts += [(f"거리 임계값 {d}", dict(max_distance=d)) for d in (20, 40, 150)]
    attempts += [(f"ID 유지 {m}프레임", dict(max_missed=m)) for m in (3, 10, 60)]
    attempts += [("칼만 필터(등속도 규칙)", dict(use_kalman=True)),
                 ("칼만 + 거리 임계값 40", dict(use_kalman=True, max_distance=40)),
                 ("칼만 + Hungarian", dict(use_kalman=True, assignment="hungarian"))]
    rows = []
    for label, options in attempts:
        scores = evaluate("crossing", detections["crossing"], **options)
        passed = [e for e in scores if e["note"] == "통과"]
        returned = [e for e in scores if e["note"] != "통과"]
        rows.append([label,
                     f"{sum(e['switches'] > 0 for e in passed)}/{len(passed)}",
                     f"{sum(e['switches'] > 0 for e in returned)}/{len(returned)}",
                     f"{summarize(scores)['switched']}/{len(scores)}"])
    header = ["시도한 규칙", "통과 시 ID Switch", "되돌아감 시 ID Switch", "합계"]
    report += ["## 겹침 문제를 규칙으로 풀어 본 시도\n", markdown_table(header, rows)]
    write_csv(RESULTS / "rule_attempts.csv", header, rows)

    text = "\n".join(report)
    (RESULTS / "tracking.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

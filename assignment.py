"""비용 행렬에서 (행, 열) 짝을 고르는 두 가지 방법. NumPy만 사용한다(scipy 없음).

- greedy_assignment    : 비용이 가장 작은 쌍부터 차례로 확정한다. 빠르지만 전체 합은 최적이 아닐 수 있다.
- hungarian_assignment : 전체 비용 합이 최소가 되는 짝을 찾는다. O(n^2 * m)
"""
import numpy as np


def greedy_assignment(cost):
    """가장 작은 비용부터 확정한다. 이미 쓰인 행/열은 건너뛴다."""
    cost = np.asarray(cost, dtype=float)
    if cost.size == 0:
        return []
    pairs, used_rows, used_cols = [], set(), set()
    for flat in np.argsort(cost, axis=None, kind="stable"):
        r, c = divmod(int(flat), cost.shape[1])
        if r in used_rows or c in used_cols:
            continue
        pairs.append((r, c))
        used_rows.add(r)
        used_cols.add(c)
        if len(pairs) == min(cost.shape):
            break
    return sorted(pairs)


def hungarian_assignment(cost):
    """Hungarian Algorithm (퍼텐셜 + 최단 증가 경로 방식).

    행 퍼텐셜 u, 열 퍼텐셜 v 를 두고 '줄인 비용' cost[i][j] - u[i] - v[j] 를 항상 0 이상으로
    유지한다. 줄인 비용이 0인 칸만으로 모든 행을 짝지으면 그 짝이 최적이다.
    행을 하나씩 추가하면서, 자리가 겹치면 기존 짝을 옮겨 주는 '증가 경로'를 찾는다.
    """
    cost = np.asarray(cost, dtype=float)
    if cost.size == 0:
        return []
    if not np.isfinite(cost).all():
        raise ValueError("비용 행렬에는 유한한 값만 넣을 수 있습니다.")
    if cost.shape[0] > cost.shape[1]:  # 행 <= 열 이 되도록 뒤집어서 푼다
        return sorted((r, c) for c, r in hungarian_assignment(cost.T))

    n, m = cost.shape
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    match = np.zeros(m + 1, dtype=int)  # match[j] = 열 j에 배정된 행 (0은 비어 있음, 1부터 시작)

    for i in range(1, n + 1):
        match[0] = i  # 0번 열은 새 행을 잠시 올려 두는 가상의 열
        j0 = 0
        min_slack = np.full(m + 1, np.inf)
        prev = np.zeros(m + 1, dtype=int)
        visited = np.zeros(m + 1, dtype=bool)
        while match[j0] != 0:
            visited[j0] = True
            i0 = match[j0]
            slack = cost[i0 - 1] - u[i0] - v[1:]
            better = ~visited[1:] & (slack < min_slack[1:])
            min_slack[1:][better] = slack[better]
            prev[1:][better] = j0
            j1 = int(np.argmin(np.where(visited[1:], np.inf, min_slack[1:]))) + 1
            delta = min_slack[j1]
            u[match[visited]] += delta
            v[visited] -= delta
            min_slack[~visited] -= delta
            j0 = j1
        while j0 != 0:  # 경로를 거꾸로 따라가며 짝을 한 칸씩 옮긴다
            match[j0] = match[prev[j0]]
            j0 = prev[j0]

    return sorted((int(match[j]) - 1, j - 1) for j in range(1, m + 1) if match[j] != 0)

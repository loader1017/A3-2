"""Greedy와 Hungarian 비교: 전체 비용, 정답률, 계산 시간.

    python evaluation/assignment_benchmark.py

n개의 점을 조금씩 움직인 뒤 원래 점과 다시 짝짓는다. 점이 많을수록(붐빌수록) 헷갈린다.
"""
import time

import numpy as np

from common import RESULTS, markdown_table, write_csv
from assignment import greedy_assignment, hungarian_assignment


def main():
    rng = np.random.default_rng(0)
    rows = []
    for n in (2, 5, 10, 20, 50):
        trials = 200
        stats = {f: [0.0, 0, 0.0] for f in (greedy_assignment, hungarian_assignment)}
        worse = 0
        for _ in range(trials):
            before = rng.uniform((0, 0), (640, 360), (n, 2))
            after = before + rng.normal(0, 20, (n, 2))
            cost = np.linalg.norm(before[:, None] - after[None], axis=2)
            totals = []
            for solve, stat in stats.items():
                t = time.perf_counter()
                pairs = solve(cost)
                stat[2] += time.perf_counter() - t
                totals.append(sum(cost[p] for p in pairs))
                stat[0] += totals[-1]
                stat[1] += sum(r == c for r, c in pairs)
            worse += totals[0] > totals[1] + 1e-9
        g, h = stats[greedy_assignment], stats[hungarian_assignment]
        rows.append([n, f"{g[0] / trials:.1f}", f"{h[0] / trials:.1f}", f"{100 * worse / trials:.0f}%",
                     f"{100 * g[1] / trials / n:.1f}%", f"{100 * h[1] / trials / n:.1f}%",
                     f"{1000 * g[2] / trials:.3f}", f"{1000 * h[2] / trials:.3f}"])
    header = ["객체 수", "Greedy 총비용", "Hungarian 총비용", "Greedy가 더 비싼 비율",
              "Greedy 정답률", "Hungarian 정답률", "Greedy ms", "Hungarian ms"]
    write_csv(RESULTS / "assignment.csv", header, rows)
    text = "## Greedy vs Hungarian (무작위 200회 평균)\n\n" + markdown_table(header, rows)
    (RESULTS / "assignment.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

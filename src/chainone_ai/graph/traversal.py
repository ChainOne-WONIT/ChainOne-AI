"""BFS 로 상·하류 공급망 체인을 찾는다."""

from collections import deque
from typing import Literal

import networkx as nx

Direction = Literal["downstream", "upstream"]


def bfs_chain(
    g: nx.MultiDiGraph, start: str, direction: Direction = "downstream", max_depth: int = 3
) -> dict[str, int]:
    """start 에서 도달 가능한 기업 → 홉 수. downstream=고객사 방향, upstream=공급사 방향."""
    if start not in g:
        return {}
    neighbors = g.successors if direction == "downstream" else g.predecessors
    depth = {start: 0}
    q = deque([start])
    while q:
        node = q.popleft()
        if depth[node] >= max_depth:
            continue
        for nxt in neighbors(node):
            if nxt not in depth:
                depth[nxt] = depth[node] + 1
                q.append(nxt)
    return depth


def chain_paths(g: nx.MultiDiGraph, start: str, max_depth: int = 3) -> list[list[str]]:
    """start 에서 시작하는 하류 방향 단순 경로들 (API 응답의 '공급망 체인')."""
    paths: list[list[str]] = []
    for target in bfs_chain(g, start, "downstream", max_depth):
        if target != start:
            paths.extend(nx.all_simple_paths(nx.DiGraph(g), start, target, cutoff=max_depth))
    return paths

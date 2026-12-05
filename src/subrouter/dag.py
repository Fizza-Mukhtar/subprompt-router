"""Dependency-graph helpers for subtask plans.

A graph is a mapping ``node -> nodes it depends on``. Plans are small (tens of
nodes at most), so plain depth-first search and Kahn's algorithm are enough.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def find_cycle(edges: Mapping[str, Sequence[str]]) -> list[str] | None:
    """Return one dependency cycle, e.g. ``["a", "b", "a"]``, or None if there is none.

    Dependencies on nodes that are not keys of ``edges`` are ignored here; the caller
    reports them separately as unknown dependencies.
    """
    unvisited, in_progress, done = 0, 1, 2
    state = dict.fromkeys(edges, unvisited)
    path: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = in_progress
        path.append(node)
        for dep in edges[node]:
            if dep not in state:
                continue
            if state[dep] == in_progress:
                start = path.index(dep)
                return [*path[start:], dep]
            if state[dep] == unvisited:
                cycle = visit(dep)
                if cycle is not None:
                    return cycle
        path.pop()
        state[node] = done
        return None

    for node in edges:
        if state[node] == unvisited:
            cycle = visit(node)
            if cycle is not None:
                return cycle
    return None


def topological_layers(edges: Mapping[str, Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    """Group nodes into layers: every node's dependencies are in earlier layers.

    Nodes in the same layer are independent and may run concurrently. Order inside a
    layer follows the mapping's order, so the result is deterministic.
    Raises ValueError on a cycle or an unknown dependency.
    """
    for node, deps in edges.items():
        unknown = [d for d in deps if d not in edges]
        if unknown:
            raise ValueError(f"node {node!r} depends on unknown nodes {unknown}")

    remaining = {node: set(deps) for node, deps in edges.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        ready = tuple(node for node, deps in remaining.items() if not deps)
        if not ready:
            raise ValueError(f"dependency cycle among {sorted(remaining)}")
        layers.append(ready)
        for node in ready:
            del remaining[node]
        for waiting_on in remaining.values():
            waiting_on.difference_update(ready)
    return tuple(layers)

"""Dependency-graph helpers."""

from __future__ import annotations

import pytest

from subrouter.dag import find_cycle, topological_layers


def test_no_cycle_in_diamond() -> None:
    edges = {"a": (), "b": ("a",), "c": ("a",), "d": ("b", "c")}
    assert find_cycle(edges) is None
    assert topological_layers(edges) == (("a",), ("b", "c"), ("d",))


@pytest.mark.parametrize(
    "edges",
    [
        {"a": ("a",)},
        {"a": ("b",), "b": ("a",)},
        {"a": ("c",), "b": ("a",), "c": ("b",), "d": ()},
    ],
    ids=["self-loop", "two-cycle", "three-cycle"],
)
def test_cycles_are_found(edges: dict[str, tuple[str, ...]]) -> None:
    cycle = find_cycle(edges)
    assert cycle is not None
    assert cycle[0] == cycle[-1]
    # Every consecutive pair in the reported cycle is a real dependency edge.
    for node, dep in zip(cycle, cycle[1:], strict=False):
        assert dep in edges[node]
    with pytest.raises(ValueError, match="cycle"):
        topological_layers(edges)


def test_independent_nodes_share_a_layer() -> None:
    assert topological_layers({"x": (), "y": (), "z": ()}) == (("x", "y", "z"),)


def test_unknown_dependency_is_rejected_by_layering() -> None:
    assert find_cycle({"a": ("ghost",)}) is None  # unknown deps are reported elsewhere
    with pytest.raises(ValueError, match="unknown"):
        topological_layers({"a": ("ghost",)})

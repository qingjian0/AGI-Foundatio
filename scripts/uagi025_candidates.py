"""Deterministic task-valid candidate sets for UAGI-025 likelihood ranking."""
from __future__ import annotations

import re
from collections import deque
from typing import Any

_MOVES = (
    (1, 0, "R"),
    (-1, 0, "L"),
    (0, 1, "D"),
    (0, -1, "U"),
)
_OPPOSITE = {"R": "L", "L": "R", "D": "U", "U": "D"}


def _grid_fields(prompt: str) -> tuple[int, int, int, int, set[tuple[int, int]], tuple[int, int], tuple[int, int]]:
    match = re.search(
        r"origin=(-?\d+),(-?\d+); width=(\d+); height=(\d+); "
        r"obstacles=([^;]+); start=(-?\d+),(-?\d+); goal=(-?\d+),(-?\d+)",
        prompt,
    )
    if match is None:
        raise ValueError("grid prompt does not match the UAGI-025 v2 schema")
    ox, oy, width, height = map(int, match.group(1, 2, 3, 4))
    obstacle_text = match.group(5)
    obstacles: set[tuple[int, int]] = set()
    if obstacle_text != "none":
        obstacles = {
            tuple(map(int, item.split(",")))
            for item in obstacle_text.split("|")
        }
    start = (int(match.group(6)), int(match.group(7)))
    goal = (int(match.group(8)), int(match.group(9)))
    return ox, oy, width, height, obstacles, start, goal


def _shortest_paths(
    origin_x: int,
    origin_y: int,
    width: int,
    height: int,
    obstacles: set[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    limit: int = 8,
) -> list[str]:
    def inside(point: tuple[int, int]) -> bool:
        return (
            origin_x <= point[0] < origin_x + width
            and origin_y <= point[1] < origin_y + height
        )

    queue = deque([(start, "")])
    distances = {start: 0}
    paths: list[str] = []
    shortest_distance: int | None = None
    while queue:
        position, path = queue.popleft()
        distance = len(path)
        if shortest_distance is not None and distance > shortest_distance:
            break
        if position == goal:
            shortest_distance = distance
            paths.append(path or "STAY")
            if len(paths) >= limit:
                break
            continue
        for dx, dy, action in _MOVES:
            candidate = (position[0] + dx, position[1] + dy)
            if not inside(candidate) or candidate in obstacles:
                continue
            next_distance = distance + 1
            previous = distances.get(candidate)
            if previous is None or next_distance <= previous:
                distances[candidate] = next_distance
                queue.append((candidate, path + action))
    if not paths:
        raise ValueError("grid prompt has no reachable goal")
    return list(dict.fromkeys(paths))


def _grid_candidates(prompt: str, target: str) -> tuple[list[str], set[str]]:
    ox, oy, width, height, obstacles, start, goal = _grid_fields(prompt)
    shortest = _shortest_paths(ox, oy, width, height, obstacles, start, goal)
    valid = set(shortest)
    candidates = list(shortest)

    def inside(point: tuple[int, int]) -> bool:
        return (
            ox <= point[0] < ox + width
            and oy <= point[1] < oy + height
        )

    for path in shortest:
        positions = [start]
        current = start
        for action in path:
            dx, dy, _ = next(move for move in _MOVES if move[2] == action)
            current = (current[0] + dx, current[1] + dy)
            positions.append(current)
        for index, position in enumerate(positions):
            for dx, dy, action in _MOVES:
                neighbor = (position[0] + dx, position[1] + dy)
                if not inside(neighbor) or neighbor in obstacles:
                    continue
                detour = path[:index] + action + _OPPOSITE[action] + path[index:]
                if detour not in candidates:
                    candidates.append(detour)
                    break
            if len(candidates) >= len(shortest) + 4:
                break
        if len(candidates) >= len(shortest) + 4:
            break

    if target not in valid:
        raise ValueError("grid target is not one of the generated shortest paths")
    return candidates, valid


def candidate_set(row: dict[str, Any]) -> tuple[list[str], set[str]]:
    """Return a deterministic candidate list and the semantically valid answer set."""
    task = str(row["task"])
    target = str(row["target"])
    prompt = str(row["prompt"])

    if task == "delayed_retrieval":
        candidates = sorted(set(re.findall(r"\b[VD]\d{6}\b", prompt)))
        if target not in candidates:
            candidates.append(target)
        return candidates, {target}
    if task in {"compositional_rules", "causal_intervention"}:
        return ["0", "1"], {target}
    if task == "selective_unknown":
        return ["blue", "red", "UNKNOWN"], {target}
    if task == "sequential_transition":
        return [str(value) for value in range(16)], {target}
    if task == "grid_planning":
        return _grid_candidates(prompt, target)
    return [target], {target}

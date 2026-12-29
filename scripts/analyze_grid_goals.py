"""Replay grid_goals.py logs. Pass the extracted goals.json as argument."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


def main():
    distances = defaultdict(Counter)
    counts = defaultdict(Counter)
    for row in json.loads(Path(sys.argv[1]).read_text()):
        g = tuple(row["goal"])
        walls = set(map(tuple, row["walls"]))
        queue = [(0, 0)]
        dist = {queue[0]: 0}
        for x, y in queue:
            for dx, dy in MOVES.values():
                p = x + dx, y + dy
                if min(p) >= 0 and max(p) < 4 and p not in walls and p not in dist:
                    dist[p] = dist[x, y] + 1
                    queue.append(p)
        if row["condition"] == "correct":
            d = distances[row["arm"], dist[g], max(g) == 3]
            d["n"] += 1
            d["ok"] += row["ok"]
        c = counts[row["arm"], row["condition"], max(g) == 3]
        c["n"] += 1
        c["ok"] += row["ok"]
        c["steps"] += len(row["moves"])
        pos = (0, 0)
        blocked = set()
        visited = set()
        previous_wall = False
        for move in row["moves"]:
            x, y = pos
            dx, dy = MOVES[move]
            dest = x + dx, y + dy
            wall = dest in walls
            edge = min(dest) < 0 or max(dest) > 3
            if previous_wall:
                c["post_wall"] += 1
                c["moved"] += not (wall or edge)
            if pos not in visited:
                visited.add(pos)
                c["first"] += 1
                c["closer"] += abs(dest[0]-g[0])+abs(dest[1]-g[1]) < abs(x-g[0])+abs(y-g[1])
                teacher = min(MOVES, key=lambda a: abs(x+MOVES[a][0]-g[0])+abs(y+MOVES[a][1]-g[1]))
                c["agree"] += move == teacher
            if wall or edge:
                c["wall" if wall else "edge"] += 1
                c["repeat"] += (pos, move) in blocked
                blocked.add((pos, move))
            else:
                pos = dest
            previous_wall = wall
        if (pos == g) != row["ok"] or len(row["moves"]) != row["steps"]:
            raise ValueError("trajectory mismatch")
    for key, values in sorted(distances.items()):
        print("distance", *key, dict(values))
    for key, values in sorted(counts.items()):
        print(*key, dict(values))


if __name__ == "__main__":
    main()

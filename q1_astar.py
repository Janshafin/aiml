import heapq

grid = [[0, 0, 0, 0],
        [1, 1, 0, 1],
        [0, 0, 0, 0],
        [0, 1, 1, 0]]
start = (0, 0)
goal = (3, 3)

def h(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

open_list = [(h(start, goal), 0, start, [start])]
visited = set()

while open_list:
    f, g, node, path = heapq.heappop(open_list)
    if node == goal:
        print("Shortest path:", path)
        print("Path cost:", g)
        break
    if node in visited:
        continue
    visited.add(node)
    for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        x, y = node[0] + dx, node[1] + dy
        if 0 <= x < len(grid) and 0 <= y < len(grid) and grid[x][y] == 0:
            heapq.heappush(open_list, (g + 1 + h((x, y), goal), g + 1, (x, y), path + [(x, y)]))

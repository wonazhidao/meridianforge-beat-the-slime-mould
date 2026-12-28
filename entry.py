'''Build a deterministic, population-aware railway from a city JSON file.'''

import json
import math
import sys
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree, Delaunay, QhullError
from scipy.spatial.distance import cdist


R = 0.999
EPS = 1e-8


def edge(a, b):
    return (a, b) if a < b else (b, a)


def norm(v):
    return np.hypot(v[..., 0], v[..., 1])


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def top(scores, count):
    return np.argsort(-scores, kind='stable')[:count]


def project(points, a, b):
    v = b - a
    t = np.clip(np.sum((points - a) * v, axis=-1) / np.maximum(np.sum(v * v, axis=-1), 1e-24), 0, 1)
    return t, a + t[..., None] * v


class Population:
    def __init__(self, people):
        rows = np.asarray(people, dtype=float).reshape(-1, 3)
        self.total = float(rows[:, 2].sum())
        xy = rows[:, :2]
        keep = (rows[:, 2] > 0) & (norm(xy - np.clip(xy, -30, 30)) <= R)
        self.xy = xy[keep]
        self.raw = rows[keep, 2]
        self.w = self.raw / max(self.total, 1)
        self.tree = cKDTree(self.xy)
        self.center_data = None
        self.hit_cache = {}

    def hits(self, a, b):
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        if (bx, by) < (ax, ay):
            ax, ay, bx, by = bx, by, ax, ay
            a, b = b, a
        key = (ax, ay, bx, by)
        cached = self.hit_cache.get(key)
        if cached is not None:
            return cached
        dx, dy = bx - ax, by - ay
        squared = dx * dx + dy * dy
        length = math.sqrt(squared)
        if length <= 2.4:
            nearby = self.tree.query_ball_point(((ax + bx) * 0.5, (ay + by) * 0.5),
                                                R + 0.5 * length + EPS, return_sorted=True)
            ids = np.asarray(nearby, dtype=np.intp)
        else:
            count = math.ceil(length / 1.8)
            samples = a + (np.arange(count + 1) / count)[:, None] * (b - a)
            nearby = self.tree.query_ball_point(samples, math.hypot(R, length / (2 * count)) + EPS,
                                                return_sorted=False)
            ids = np.unique(np.concatenate([np.asarray(row, dtype=np.intp) for row in nearby]))
        if len(ids):
            x = self.xy[ids, 0] - ax
            y = self.xy[ids, 1] - ay
            if squared > 1e-24:
                t = np.minimum(1.0, np.maximum(0.0, (x * dx + y * dy) / squared))
                x -= t * dx
                y -= t * dy
            ids = ids[x * x + y * y <= R * R + 1e-12]
        if len(self.hit_cache) >= 32768:
            self.hit_cache.clear()
        self.hit_cache[key] = ids
        return ids

    def dense_points(self, middle, uncovered, count):
        ids = np.asarray(sorted(self.tree.query_ball_point(middle, 1.5)), dtype=np.intp)
        ids = ids[uncovered[ids]]
        return np.clip(self.xy[ids[top(self.raw[ids], count)]], -30, 30)

    def centers(self):
        if self.center_data is not None:
            return self.center_data
        xy = self.xy
        seeds = xy[top(self.w, 4500)]
        if len(xy) > 1:
            distance, ids = self.tree.query(seeds, k=min(9, len(xy)))
            a, b = np.nonzero((distance > EPS) & (distance < 2 * R - 0.002))
            mids = 0.5 * (seeds[a] + xy[ids[a, b]])
            if len(mids):
                delta = xy[ids[a, b]] - seeds[a]
                perpendicular = np.column_stack((-delta[:, 1], delta[:, 0])) / distance[a, b, None]
                height = np.sqrt(np.maximum(0, (R - 0.001)**2 - 0.25 * distance[a, b]**2))
                offsets = 0.70 * height[:, None] * perpendicular
                xy = np.vstack((xy, mids, mids + offsets, mids - offsets))
        centers = np.unique(np.round(np.clip(xy, -30, 30), 6), axis=0)
        lists = self.tree.query_ball_point(centers, R - 0.0001, return_sorted=True)
        indptr = np.r_[0, np.cumsum([len(row) for row in lists])]
        indices = np.fromiter((i for row in lists for i in row), dtype=np.intp, count=int(indptr[-1]))
        disks = csr_matrix((np.ones(len(indices)), indices, indptr), shape=(len(centers), len(self.xy)))
        self.center_data = centers, disks
        return self.center_data


class Network:
    def __init__(self, pop, xy, links):
        self.pop = pop
        self.xy = list(xy)
        self.adj = [set() for _ in self.xy]
        self.links = {}
        self.count = np.zeros(len(pop.w), dtype=np.int32)
        self._mask = np.zeros(len(pop.w), dtype=bool)
        self.mass = 0.0
        self.edit((), links)

    def append(self, point):
        self.xy.append(point)
        self.adj.append(set())
        return len(self.xy) - 1

    def undo_append(self):
        self.xy.pop()
        self.adj.pop()

    def edit(self, remove, add, floor=-1, move=None, validate=None, moves=()):
        gone = sorted(set(remove))
        removed = set(gone)
        added = sorted(e for e in {edge(a, b) for a, b in add if a != b}
                       if e in removed or e not in self.links)
        moved = dict(moves)
        if move is not None:
            moved[move[0]] = move[1]
        if any(edge(u, v) not in removed for u in moved for v in self.adj[u]):
            raise ValueError('Moving a vertex requires refreshing every incident edge')
        if moved:
            hits_new = [((a, b), self.pop.hits(moved.get(a, self.xy[a]),
                                               moved.get(b, self.xy[b])))
                        for a, b in added]
        else:
            hits_new = [(e, self.pop.hits(self.xy[e[0]], self.xy[e[1]])) for e in added]
        counts, weights = self.count, self.pop.w
        mass = self.mass
        for e in gone:
            ids = self.links[e]
            counts[ids] -= 1
            mass -= float(weights[ids[counts[ids] == 0]].sum())
        for e, ids in hits_new:
            mass += float(weights[ids[counts[ids] == 0]].sum())
            counts[ids] += 1
        accepted = False
        try:
            accepted = mass + 1e-11 >= floor and (validate is None or validate())
        finally:
            if not accepted:
                for _, ids in hits_new:
                    counts[ids] -= 1
                for e in gone:
                    counts[self.links[e]] += 1
        if not accepted:
            return False
        for u, point in moved.items():
            self.xy[u] = point
        self.mass = mass
        for a, b in gone:
            del self.links[a, b]
            self.adj[a].remove(b)
            self.adj[b].remove(a)
        for (a, b), ids in hits_new:
            self.links[a, b] = ids
            self.adj[a].add(b)
            self.adj[b].add(a)
        return True

    def marginal(self, old, new):
        cnt = self.count
        w = self.pop.w
        gain = float(w[new[cnt[new] == 0]].sum()) if len(new) else 0.0
        unique = old[cnt[old] == 1]
        if not len(unique):
            return gain
        if not len(new):
            return gain - float(w[unique].sum())
        m = self._mask
        m[new] = True
        loss = float(w[unique[~m[unique]]].sum())
        m[new] = False
        return gain - loss

    def geometry(self):
        p = np.asarray(self.xy)
        es = np.asarray(sorted(self.links), dtype=np.intp).reshape(-1, 2)
        return p[es[:, 0]], p[es[:, 1]]


def planarize(xy, links, k):
    xy = list(xy)
    lookup = {}
    representative = []
    for i, p in enumerate(xy):
        representative.append(lookup.setdefault(tuple(np.round(p, 8)), i))
    es = np.asarray(sorted({edge(representative[a], representative[b]) for a, b in links
                            if representative[a] != representative[b]}), dtype=np.intp).reshape(-1, 2)
    p = np.asarray(xy)
    a, b = p[es[:, 0]], p[es[:, 1]]
    v = b - a
    low, high = np.minimum(a, b), np.maximum(a, b)
    div = [[] for _ in es]
    for i, (u, w) in enumerate(es):
        js = np.flatnonzero(np.all((low[i] <= high[i + 1:] + EPS) & (high[i] >= low[i + 1:] - EPS), axis=1)) + i + 1
        if not len(js):
            continue
        delta = a[js] - a[i]
        den = cross(v[i], v[js])
        transverse = np.abs(den) > 1e-10
        js_cross = js[transverse]
        t = cross(delta[transverse], v[js_cross]) / den[transverse]
        s = cross(delta[transverse], v[i]) / den[transverse]
        valid = (t >= -EPS) & (t <= 1 + EPS) & (s >= -EPS) & (s <= 1 + EPS)
        for j, x, y in zip(js_cross[valid], t[valid], s[valid]):
            ix, iy = EPS < x < 1 - EPS, EPS < y < 1 - EPS
            if not (ix or iy):
                continue
            if not ix:
                node = int(u if x < 0.5 else w)
            elif not iy:
                node = int(es[j, int(y >= 0.5)])
            else:
                point = np.clip(a[i] + x * v[i], -30, 30)
                node = lookup.setdefault(tuple(np.round(point, 8)), len(xy))
                if node == len(xy):
                    xy.append(point)
            if ix:
                div[i].append((float(x), node))
            if iy:
                div[j].append((float(y), node))
        for j in js[~transverse & (np.abs(cross(delta, v[i])) < 1e-9)]:
            for x, y in ((i, j), (j, i)):
                vv = float(v[x] @ v[x])
                if vv < 1e-20:
                    continue
                for node in es[y]:
                    t0 = float((p[node] - a[x]) @ v[x]) / vv
                    if EPS < t0 < 1 - EPS:
                        div[x].append((t0, int(node)))
    result = {edge(i, representative[i]) for i in range(k) if i != representative[i]}
    for (a, b), splits in zip(es, div):
        chain = [int(a), *(node for _, node in sorted(splits)), int(b)]
        result.update(edge(u, v) for u, v in zip(chain, chain[1:]) if u != v)
    return xy, sorted(result)


def clearance(a, b, starts, ends):
    length = float(norm(b - a))
    if length < 0.015:
        return False
    unit = (b - a) / length
    # A rejected pair has points within 0.16 km on both finite segments.
    pad = 0.160000001
    nearby = np.all((np.minimum(starts, ends) <= np.maximum(a, b) + pad)
                    & (np.maximum(starts, ends) >= np.minimum(a, b) - pad), axis=1)
    if not nearby.any():
        return True
    starts, ends = starts[nearby], ends[nearby]
    v = ends - starts
    size = norm(v)
    along = v @ unit
    parallel = (np.abs(along) >= 0.966 * size) & (size > 0.10)
    if not parallel.any():
        return True
    start = starts[parallel] - a
    p = start @ unit
    q = p + along[parallel]
    lo = np.maximum(0, np.minimum(p, q))
    hi = np.minimum(length, np.maximum(p, q))
    slope = cross(unit, v[parallel]) / along[parallel]
    lane = cross(unit, start)
    close = np.maximum(np.abs(lane + slope * (lo - p)), np.abs(lane + slope * (hi - p))) < 0.16
    return not np.any(close & (hi - lo > np.minimum(0.42, 0.72 * np.minimum(length, size[parallel]))))


def median(points, start=None, steps=24):
    q = points.mean(axis=0) if start is None else start.copy()
    for _ in range(steps):
        w = 1 / np.maximum(norm(points - q), 1e-7)
        q = (w @ points) / w.sum()
    return np.clip(q, -30, 30)


def fermat_point(points):
    a, b, c = points
    ab, ac, bc = b - a, c - a, c - b
    area = abs(float(cross(ab, ac)))
    dots = np.array([ab @ ac, -ab @ bc, ac @ bc], dtype=float)
    den = area + math.sqrt(3.0) * dots
    i = int(np.argmin(den))
    if den[i] <= 1e-13 or area <= 1e-14:
        return points[i].copy()
    weights = den.min() / den
    return np.clip((weights @ points) / weights.sum(), -30, 30)


def geometric_goal(points, here):
    if len(points) == 1:
        return points[0]
    if len(points) == 2:
        return project(here, points[0], points[1])[1]
    if len(points) == 3:
        return fermat_point(points)
    q = here.copy()
    for _ in range(36):
        delta = points - q
        distances = norm(delta)
        free = distances > 1e-10
        if not free.any():
            break
        weights = 1.0 / distances[free]
        direction = weights @ delta[free]
        size = math.hypot(float(direction[0]), float(direction[1]))
        fixed = len(points) - int(free.sum())
        if size <= fixed + 1e-10:
            break
        step = direction * ((1.0 - fixed / size) / weights.sum())
        q = q + step
        if float(step @ step) < 1e-14:
            break
    return np.clip(q, -30, 30)


def steiner_options(net):
    options = []
    for u, neighbors in enumerate(net.adj):
        for a, b in combinations(sorted(neighbors), 2):
            x, y = net.xy[a] - net.xy[u], net.xy[b] - net.xy[u]
            dx, dy = float(norm(x)), float(norm(y))
            if min(dx, dy) < 0.08 or float(x @ y) <= -0.495 * dx * dy:
                continue
            points = np.asarray([net.xy[u], net.xy[a], net.xy[b]])
            s = fermat_point(points)
            ds = norm(points - s)
            save = dx + dy - float(ds.sum())
            if save > 0.035 and ds.min() > 0.025:
                options.append((save, u, a, b, s))
    return sorted(options, key=lambda item: (-item[0], *item[1:4]))


def start_tree(p, pop, discount):
    d = cdist(p, p)
    weight = np.maximum(d, 1e-10)
    near = np.argsort(d, axis=1, kind='stable')[:, :min(len(p), 15)]
    pairs = sorted({edge(i, int(j)) for i, row in enumerate(near) for j in row if i != j})
    for a, b in pairs:
        km = float(d[a, b])
        mass = float(pop.w[pop.hits(p[a], p[b])].sum())
        reward = min(1.7, 310 * mass / (km + 0.85))
        weight[a, b] = weight[b, a] = max(km, 1e-10) / (1 + discount * reward)
    np.fill_diagonal(weight, 0)
    mst = minimum_spanning_tree(csr_matrix(weight)).tocoo()
    net = Network(pop, p, zip(mst.row, mst.col))
    for _ in range(26):
        chosen = None
        for saving, u, a, b, s in steiner_options(net)[:9]:
            remove = (edge(u, a), edge(u, b))
            old = np.union1d(*(net.links[e] for e in remove))
            new = np.unique(np.concatenate([pop.hits(net.xy[v], s) for v in (u, a, b)]))
            lost = old[(net.count[old] <= 1 + np.isin(old, net.links[remove[0]]) * np.isin(old, net.links[remove[1]]))]
            lost = np.setdiff1d(lost, new, assume_unique=True)
            gain = new[net.count[new] == 0]
            merit = saving + 240 * discount * float(pop.w[gain].sum() - pop.w[lost].sum())
            if merit > 0.035 and (chosen is None or merit > chosen[0]):
                chosen = merit, u, a, b, s, remove
        if chosen is None:
            break
        _, u, a, b, s, remove = chosen
        r = net.append(s)
        net.edit(remove, [(u, r), (a, r), (b, r)])
    return planarize(net.xy, net.links, len(p))


def start_ring(p, pop=None, reward_scale=0.36, starts=10):
    n = len(p)
    d = cdist(p, p)
    if pop is not None:
        near = np.argsort(d, axis=1, kind='stable')[:, :min(n, 13)]
        pairs = sorted({edge(i, int(j)) for i, row in enumerate(near) for j in row if i != j})
        disks = [pop.hits(q, q) for q in p]
        for a, b in pairs:
            km = float(d[a, b])
            hits = pop.hits(p[a], p[b])
            interior = np.setdiff1d(hits, np.union1d(disks[a], disks[b]), assume_unique=True)
            mass = float(pop.w[interior].sum())
            reward = min(1.0, 390 * mass / (km + 0.7))
            d[a, b] = d[b, a] = km * (1 - reward_scale * reward)
    best = math.inf, []
    for start in range(min(starts, n)):
        tour, left = [start], set(range(n)) - {start}
        while left:
            v = min(left, key=lambda u: (d[tour[-1], u], u))
            tour.append(v)
            left.remove(v)
        for _ in range(35):
            improved = False
            for i in range(n - 2):
                a, b = tour[i:i + 2]
                for j in range(i + 2, n - int(i == 0)):
                    c, e = tour[j], tour[(j + 1) % n]
                    if d[a, c] + d[b, e] < d[a, b] + d[c, e] - EPS:
                        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                        b = c
                        improved = True
            if not improved:
                break
        length = sum(d[tour[i - 1], tour[i]] for i in range(n))
        if length < best[0]:
            best = length, tour
    tour = best[1]
    return planarize(p, [edge(tour[i - 1], tour[i]) for i in range(n)], n)


def start_sparse(p, solver):
    n = len(p)
    if n < 4:
        return None
    distances = cdist(p, p)
    if np.any(distances[np.triu_indices(n, 1)] < 0.015):
        return None
    tree = minimum_spanning_tree(csr_matrix(distances)).tocoo()
    links = {edge(int(a), int(b)) for a, b in zip(tree.row, tree.col)}
    if len(links) != n - 1:
        return None
    a, b = np.triu_indices(n, 1)
    km = distances[a, b]
    mid = 0.5 * (p[a] + p[b])
    nearest = cKDTree(p).query(mid, k=1)[0]
    gabriel = nearest >= 0.5 * km - EPS
    available = np.asarray([(int(u), int(v)) not in links for u, v in zip(a, b)])
    xy = list(p)
    for _ in range(min(n, 48)):
        mean, critical, total, dist, cut, bridges = solver.stats(xy, links, full=True)
        if cut is None:
            return None
        if not bridges:
            break
        saved = cut[a, b]
        ids = np.flatnonzero(available & (saved > EPS))
        if not len(ids):
            return None
        stretch = np.maximum(0.0, dist[a[ids], b[ids]] / km[ids] - 1.0)
        priority = saved[ids] / (km[ids] + 0.32)
        priority *= 1.0 + 0.20 * gabriel[ids] + 0.075 * np.minimum(stretch, 5.0)
        coords = np.asarray(xy)
        es = np.asarray(sorted(links), dtype=np.intp)
        starts, ends = coords[es[:, 0]], coords[es[:, 1]]
        best = None
        valid = 0
        for pos in top(priority, min(72, len(ids))):
            idx = int(ids[pos])
            u, v = int(a[idx]), int(b[idx])
            if not clearance(p[u], p[v], starts, ends):
                available[idx] = False
                continue
            delta = np.minimum(dist[u, solver.i] + dist[v, solver.j],
                               dist[v, solver.i] + dist[u, solver.j]) + km[idx]
            gain = float(np.mean(np.maximum(0.0, dist[solver.i, solver.j] - delta) / solver.euclid))
            merit = priority[pos] * (1.0 + 0.48 * min(1.0, gain / max(0.012, mean - solver.detour)))
            if best is None or merit > best[0]:
                best = merit, idx, u, v
            valid += 1
            if valid >= 16:
                break
        if best is None:
            return None
        _, idx, u, v = best
        available[idx] = False
        xy, links = planarize(xy, [*sorted(links), (u, v)], n)
        links = set(links)
    mean, critical, total, _, _, bridges = solver.stats(xy, links)
    if bridges or not math.isfinite(mean):
        return None
    return refine_sparse(xy, links, solver, mean)


def start_gabriel(p, solver):
    n = len(p)
    if n < 4 or not len(solver.euclid) or solver.euclid.min() < 0.015:
        return None
    if len(np.unique(p, axis=0)) != n:
        return None
    try:
        triangles = Delaunay(p).simplices
    except QhullError:
        return None
    links = {edge(int(u), int(v)) for tri in triangles for u, v in combinations(tri, 2)}
    if len(links) < n:
        return None
    xy = list(p)
    mean, _, _, _, _, bridges = solver.stats(xy, links)
    if bridges or not math.isfinite(mean):
        return None
    es = np.asarray(sorted(links), dtype=np.intp)
    a, b = es.T
    lengths = norm(p[a] - p[b])
    nearest = cKDTree(p).query(0.5 * (p[a] + p[b]), k=1)[0]
    gabriel = nearest >= 0.5 * lengths - EPS
    degree = np.bincount(es.ravel(), minlength=n)
    net = Network(solver.pop, xy, links)
    cap = max(mean, solver.detour)
    # Remove expensive non-Gabriel chords first, including exposed hull edges.
    priority = lengths * np.where(gabriel, 1.0, 1.65)
    for idx in top(priority, min(len(es), 240)):
        u, v = int(a[idx]), int(b[idx])
        if min(degree[u], degree[v]) <= 2:
            continue
        e = (u, v)
        ids = net.links[e]
        loss = float(solver.pop.w[ids[net.count[ids] == 1]].sum())
        if 390 * min(loss, max(0.0, solver.target - net.mass + loss)) >= lengths[idx]:
            continue
        trial = net.links.keys() - {e}
        d, _, _, _, _, remaining = solver.stats(xy, trial, cap=cap)
        if d > cap or remaining:
            continue
        net.edit([e], [])
        degree[u] -= 1
        degree[v] -= 1
        mean = d
    return refine_sparse(net.xy, net.links, solver, mean)


def refine_sparse(xy, links, solver, mean):
    n = solver.k
    net = Network(solver.pop, xy, links)
    cap = max(mean, solver.detour)
    order = sorted((-math.dist(xy[u], xy[v]), (u, v)) for u, v in links)
    for neg_km, e in order[:48]:
        if min(len(net.adj[u]) for u in e) <= 2:
            continue
        ids = net.links[e]
        loss = float(solver.pop.w[ids[net.count[ids] == 1]].sum())
        if 420 * loss >= -neg_km:
            continue
        d, _, _, _, _, remaining = solver.stats(net.xy, net.links.keys() - {e}, cap=cap)
        if d <= cap and not remaining:
            net.edit([e], [])
    for _ in range(8):
        accepted = False
        for saving, u, v, w, point in steiner_options(net)[:14]:
            if len(net.adj[u]) < 3:
                continue
            old = {edge(u, v), edge(u, w)}
            rest = net.links.keys() - old
            es = np.asarray(sorted(rest), dtype=np.intp).reshape(-1, 2)
            coords = np.asarray(net.xy)
            starts, ends = coords[es[:, 0]], coords[es[:, 1]]
            for node in (u, v, w):
                if not clearance(coords[node], point, starts, ends):
                    break
                starts = np.vstack((starts, coords[node]))
                ends = np.vstack((ends, point))
            else:
                r = net.append(point)
                add = {edge(node, r) for node in (u, v, w)}
                d, _, _, _, _, remaining = solver.stats(net.xy, rest | add, cap=cap)
                if d <= cap and not remaining and net.edit(old, add, net.mass - saving / 480):
                    accepted = True
                    break
                net.undo_append()
        if not accepted:
            break
    xy, links = planarize(net.xy, net.links, n)
    d, _, _, _, _, bridges = solver.stats(xy, links)
    return (xy, links) if math.isfinite(d) and not bridges else None


class Backbone:
    def __init__(self, peaks, pop, detour, bridge, target):
        self.k = len(peaks)
        i, j = np.triu_indices(self.k, 1)
        ds = norm(peaks[i] - peaks[j])
        keep = ds > 1e-7
        self.i, self.j, self.euclid = i[keep], j[keep], ds[keep]
        self.pop, self.detour, self.bridge, self.target = pop, detour, bridge, target

    def stats(self, xy, links, full=False, cap=math.inf):
        p = np.asarray(xy)
        es = np.asarray(sorted(links), dtype=np.intp).reshape(-1, 2)
        a, b = es.T
        lengths = norm(p[a] - p[b])
        total = float(lengths.sum())
        n = len(p)
        graph = csr_matrix((np.tile(lengths, 2), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
        d = dijkstra(graph, directed=True, indices=None if full else np.arange(self.k))
        mean = float((d[self.i, self.j] / self.euclid).mean()) if len(self.i) else 1.0
        if not np.isfinite(mean) or mean > cap:
            return mean, math.inf, total, d, None, set()
        adj = [[] for _ in p]
        for u, v, length in zip(a.tolist(), b.tolist(), lengths.tolist()):
            adj[u].append((v, length))
            adj[v].append((u, length))
        entered, low = [-1] * n, [-1] * n
        peaks = [int(u < self.k) for u in range(n)]
        entered[0] = low[0] = 0
        order = [0]
        stack = [(0, -1, 0.0, iter(adj[0]))]
        bridges, critical = set(), []
        while stack:
            u, parent, length, neighbors = stack[-1]
            item = next(neighbors, None)
            if item is not None:
                v, km = item
                if entered[v] < 0:
                    entered[v] = low[v] = len(order)
                    order.append(v)
                    stack.append((v, u, km, iter(adj[v])))
                elif v != parent:
                    low[u] = min(low[u], entered[v])
                continue
            stack.pop()
            if parent >= 0:
                low[parent] = min(low[parent], low[u])
                peaks[parent] += peaks[u]
                if low[u] > entered[parent]:
                    bridges.add(edge(u, parent))
                    if 0 < peaks[u] < self.k:
                        critical.append((entered[u], len(order), length))
        if peaks[0] != self.k or any(adj[u] for u, t in enumerate(entered) if t < 0):
            return math.inf, math.inf, total, d, None, bridges
        cut = None
        if full:
            cut = np.zeros((n, n))
            for start, end, km in critical:
                inner, outer = order[start:end], order[:start] + order[end:]
                cut[np.ix_(inner, outer)] += km
                cut[np.ix_(outer, inner)] += km
        return mean, sum(item[2] for item in critical), total, d, cut, bridges

    def feasible(self, xy, links):
        d, b, length, *_ = self.stats(xy, links, cap=self.detour + EPS)
        return d <= self.detour + EPS and b <= self.bridge * length + EPS

    def augment(self, net, steps=54):
        for _ in range(steps):
            mean, bridge, length, dist, cut, _ = self.stats(net.xy, net.links, full=True)
            need_d = max(0.0, mean - self.detour)
            need_b = max(0.0, bridge - self.bridge * length)
            # A bridge-only repair should not pay for unnecessary detour reductions.
            bridge_only = need_d <= EPS and need_b > EPS
            if cut is None or (need_d <= EPS and need_b <= EPS):
                break
            p = np.asarray(net.xy)
            es = np.asarray(sorted(net.links), dtype=np.intp)
            starts, ends = p[es[:, 0]], p[es[:, 1]]
            sizes = norm(ends - starts)
            active = np.unique(es)
            t, _ = project(p[active, None, :], starts[None, :, :], ends[None, :, :])
            ai, ei = np.nonzero((t > 0.015) & (t < 0.985) & (sizes > 0.14))
            ai0, aj0 = np.triu_indices(len(active), 1)
            u = np.r_[active[ai0], active[ai]]
            v = np.r_[active[aj0], es[ei, 0]]
            w = np.r_[active[aj0], es[ei, 1]]
            t = np.r_[np.zeros(len(ai0)), t[ai, ei]]
            foot = p[v] + t[:, None] * (p[w] - p[v])
            km, host = norm(foot - p[u]), norm(p[w] - p[v])
            lv, lw = t * host, (1 - t) * host
            gap = np.minimum(dist[u, v] + lv, dist[u, w] + lw) - km
            saved = (1 - t) * cut[u, v] + t * cut[u, w]
            ok = (km > 0.055) & ((gap > 0.085) | (saved > 0.025))
            for idx in np.flatnonzero(ok & (v == w)):
                if edge(int(u[idx]), int(v[idx])) in net.links:
                    ok[idx] = False
            if bridge_only:
                ok &= saved > EPS
            ids = np.flatnonzero(ok)
            if not len(ids):
                break
            cost = (km[ids] + 0.8)**0.90
            local = np.maximum(gap[ids], 0)
            score_d = np.minimum(local, 22) * np.sqrt(np.minimum(local / (km[ids] + 0.8), 6)) / cost
            score_b = np.minimum(saved[ids], need_b + 7) / cost
            direct = ids[(v[ids] == w[ids]) & (u[ids] < self.k) & (v[ids] < self.k)]
            shortlist = np.unique(np.r_[ids[top(score_d, 105 if need_d > EPS else 25)],
                                       ids[top(score_b, 95 if need_b > EPS else 8)],
                                       direct[top(gap[direct] / (km[direct] + 1), 22)]])
            old = dist[self.i, self.j]
            base = dist[:self.k]

            def merit(detour_gain, cut_gain, distance):
                gd = np.minimum(detour_gain, need_d) / max(0.012, need_d) if need_d > EPS else 0.0
                gb = np.minimum(cut_gain, need_b) / max(1.0, need_b) if need_b > EPS else 0.0
                if bridge_only:
                    return gb / (distance + 0.16)**1.03
                return (gd + gb) / (distance + 0.48)**0.94

            def distances(ids):
                left = base[:, u[ids]].T
                right = np.minimum(base[:, v[ids]].T + lv[ids, None], base[:, w[ids]].T + lw[ids, None])
                return old - np.minimum(left[:, self.i] + right[:, self.j], left[:, self.j] + right[:, self.i])

            def gain(delta, distance):
                return np.sum(np.maximum(0, delta - distance) / self.euclid, axis=-1) / max(1, len(old))

            straight = np.empty(len(shortlist))
            for lo in range(0, len(shortlist), 48):
                ids = shortlist[lo:lo + 48]
                straight[lo:lo + len(ids)] = merit(gain(distances(ids), km[ids, None]), saved[ids], km[ids])
            best = None
            uncovered = net.count == 0
            remaining = max(0.0, self.target - net.mass)
            reward = 1.0 if remaining > 0.015 else 0.38 + 0.62 * remaining / 0.015
            valid = 0
            for pos in top(straight, len(straight)):
                idx = int(shortlist[pos])
                if straight[pos] <= 1e-10:
                    break
                a, b = p[u[idx]], foot[idx]
                straight_ok = clearance(a, b, starts, ends)
                variants = [(None, float(km[idx]))] if straight_ok else []
                if km[idx] > 3:
                    for point in self.pop.dense_points(0.5 * (a + b), uncovered, 2):
                        bent = float(norm(point - a) + norm(point - b))
                        if 0.009 < bent - km[idx] <= min(0.85, 0.17 * km[idx]):
                            if clearance(a, point, starts, ends) and clearance(point, b, starts, ends):
                                variants.append((point, bent))
                if not variants:
                    continue
                valid += 1
                delta = distances(np.asarray([idx]))[0] if any(point is not None for point, _ in variants) else None
                for point, distance in variants:
                    if point is None:
                        quality = straight[pos]
                        hits = self.pop.hits(a, b)
                    else:
                        quality = float(merit(gain(delta, distance), saved[idx], distance))
                        hits = np.union1d(self.pop.hits(a, point), self.pop.hits(point, b))
                    mass = float(self.pop.w[hits[uncovered[hits]]].sum())
                    score = quality * (1 + reward * min(1.85, 350 * mass / (distance + 0.85)))
                    if score > 1e-10 and (best is None or score > best[0]):
                        best = score, idx, point
                if valid >= 27:
                    break
            if best is None:
                break
            _, idx, bend = best
            a, b, c = int(u[idx]), int(v[idx]), int(w[idx])
            xy, links = list(net.xy), set(net.links)
            if b != c:
                end = len(xy)
                xy.append(foot[idx])
                links.remove(edge(b, c))
                links.update((edge(b, end), edge(c, end)))
            else:
                end = b
            if bend is None:
                links.add(edge(a, end))
            else:
                mid = len(xy)
                xy.append(bend)
                links.update((edge(a, mid), edge(mid, end)))
            xy, links = planarize(xy, links, self.k)
            net = Network(self.pop, xy, links)
        return net

    def prune(self, net, floor=None, passes=1):
        p = net.xy
        current_mean, current_critical, current_length, _, _, bridges = self.stats(p, net.links)
        order = sorted((-math.dist(p[a], p[b]), (a, b)) for a, b in net.links)
        for _ in range(passes):
            changed = False
            for neg_km, e in order:
                if e not in net.links:
                    continue
                a, b = e
                if (a < self.k and len(net.adj[a]) == 1) or (b < self.k and len(net.adj[b]) == 1):
                    continue
                leaf = e in bridges
                if leaf:
                    removable = ((a >= self.k and len(net.adj[a]) == 1)
                                 or (b >= self.k and len(net.adj[b]) == 1))
                    if not removable or (passes == 1 and a < self.k):
                        continue
                ids = net.links[e]
                loss = float(self.pop.w[ids[net.count[ids] == 1]].sum())
                if floor is None:
                    deficit = min(loss, max(0.0, self.target - net.mass + loss))
                    if 480 * deficit > -neg_km + 0.10:
                        continue
                if floor is not None and net.mass - loss < floor - 1e-11:
                    continue
                if leaf:
                    mean, critical, length = current_mean, current_critical, current_length + neg_km
                    trial_bridges = bridges - {e}
                else:
                    mean, critical, length, _, _, trial_bridges = self.stats(
                        p, net.links.keys() - {e}, cap=self.detour + EPS)
                if mean <= self.detour + EPS and critical <= self.bridge * length + EPS:
                    if net.edit([e], [], -1 if floor is None else floor):
                        changed = True
                        current_mean, current_critical, current_length = mean, critical, length
                        bridges = trial_bridges
            if not changed:
                break

    def bend_existing(self, net):
        cache = {}
        for _ in range(18):
            remaining = self.target + 0.0005 - net.mass
            if remaining < 0.00012:
                break
            candidates = []
            uncovered = net.count == 0
            p = net.xy
            order = sorted(net.links, key=lambda e: (-float(norm(p[e[0]] - p[e[1]])), e))[:44]
            for e in order:
                a, b = p[e[0]], p[e[1]]
                vector = b - a
                length = float(norm(vector))
                if length < 2.4:
                    break
                unit = vector / length
                paths = []
                if e not in cache:
                    normal = np.array([-unit[1], unit[0]])
                    cache[e] = {}
                    paths.extend((a + t * vector + h * normal,) for t in (0.33, 0.50, 0.67)
                                 for h in (-1.36, -0.68, 0.68, 1.36) if abs(h) < 0.36 * length)
                    if length > 8.0:
                        for left, right in ((0.23, 0.77), (0.33, 0.67)):
                            for h in (-1.45, -0.95, -0.48, 0.48, 0.95, 1.45):
                                offset = h * normal
                                paths.append((a + left * vector + offset, a + right * vector + offset))
                paths.extend((point,) for point in self.pop.dense_points(0.5 * (a + b), uncovered, 2))
                for path in paths:
                    points = np.round(np.clip(path, -30, 30), 8)
                    key = tuple(map(tuple, points))
                    if key in cache[e]:
                        continue
                    chain = np.vstack((a, points, b))
                    steps = np.diff(chain, axis=0)
                    extra = float(norm(steps).sum()) - length
                    if len(points) == 2:
                        if not (0.006 < extra <= 0.75) or np.min(steps @ unit) < 0.5:
                            continue
                    elif not 0.012 < extra < min(1.12, 0.24 * length):
                        continue
                    hits = np.unique(np.concatenate([self.pop.hits(x, y) for x, y in zip(chain, chain[1:])]))
                    cache[e][key] = (extra, points, hits)
                for extra, points, hits in cache[e].values():
                    mass = net.marginal(net.links[e], hits)
                    efficiency = min(mass, remaining) / (extra + 0.09)
                    if mass > 0.00028 and efficiency > 0.0021:
                        candidates.append((efficiency, e, points))
            accepted = False
            for _, (u, v), points in sorted(candidates, key=lambda x: (-x[0], x[1]))[:24]:
                other = net.links.keys() - {(u, v)}
                es = np.asarray(sorted(other), dtype=np.intp).reshape(-1, 2)
                p0 = np.asarray(p)
                starts, ends = p0[es[:, 0]], p0[es[:, 1]]
                chain = np.vstack((p[u], points, p[v]))
                for a, b in zip(chain, chain[1:]):
                    if not clearance(a, b, starts, ends):
                        break
                    starts = np.vstack((starts, a))
                    ends = np.vstack((ends, b))
                else:
                    nodes = [u, *(net.append(point) for point in points), v]
                    add = {edge(a, b) for a, b in zip(nodes, nodes[1:])}
                    if self.feasible(p, other | add):
                        net.edit([(u, v)], add)
                        accepted = True
                        break
                    for _ in points:
                        net.undo_append()
            if not accepted:
                break

    def relax(self, net, floor, sweeps, polish=False):
        if polish:
            self.polish_geometry(net, floor, sweeps)
            return
        for _ in range(sweeps):
            saving = 0.0
            for u in range(self.k, len(net.xy)):
                ns = sorted(net.adj[u])
                if not ns:
                    continue
                here = net.xy[u]
                points = np.asarray([net.xy[v] for v in ns])
                old = [edge(u, v) for v in ns]
                before = float(norm(points - here).sum())
                if len(ns) <= 2:
                    add = [edge(*ns)] if len(ns) == 2 else []
                    km = float(norm(points[0] - points[1])) if add else 0.0
                    if before - km > 0.008:
                        rest = net.links.keys() - set(old)
                        es = np.asarray(sorted(rest), dtype=np.intp).reshape(-1, 2)
                        p = np.asarray(net.xy)
                        clean = not add or add[0] in rest or clearance(points[0], points[1], p[es[:, 0]], p[es[:, 1]])
                        if clean and self.feasible(net.xy, rest | set(add)) and net.edit(old, add, floor):
                            saving += before - km
                            continue
                goal = geometric_goal(points, here)
                if before - float(norm(points - goal).sum()) < 0.008:
                    continue
                rest = np.asarray(sorted(net.links.keys() - set(old)), dtype=np.intp).reshape(-1, 2)
                p = np.asarray(net.xy)
                starts, ends = p[rest[:, 0]], p[rest[:, 1]]
                low, high = 0.0, 1.0
                for step in range(8 if len(ns) == 1 else 4):
                    fraction = 1.0 if step == 0 and len(ns) > 1 else (low + high) * 0.5
                    point = np.clip(here + fraction * (goal - here), -30.0, 30.0)
                    lengths = norm(points - point)
                    delta = before - float(lengths.sum())
                    if delta < 0.004:
                        low = fraction
                        continue
                    if lengths.min() < 0.012 or not all(clearance(point, q, starts, ends) for q in points):
                        high = fraction
                        continue
                    trial = list(net.xy)
                    trial[u] = point
                    if net.edit(old, old, floor, (u, point),
                                validate=lambda: self.feasible(trial, net.links)):
                        low = fraction
                        if len(ns) > 1:
                            break
                    else:
                        high = fraction
                saving += before - float(norm(points - net.xy[u]).sum())
            if saving < 0.035:
                break

    def polish_geometry(self, net, floor, sweeps, spur_only=False):
        def leaf_goal(u, v):
            origin = net.xy[v]
            direction = net.xy[u] - origin
            length = math.hypot(*direction)
            if length < 0.016:
                return origin
            ids = net.links[edge(u, v)]
            ids = ids[net.count[ids] == 1]
            if not len(ids):
                return origin
            delta = self.pop.xy[ids] - origin
            squared = np.einsum('ij,ij->i', delta, delta)
            active = squared > R * R + 1e-12
            if not active.any():
                return origin
            delta, squared = delta[active], squared[active]
            unit = direction / length
            angles = np.arctan2(cross(unit, delta), delta @ unit)
            half = np.arcsin(np.minimum(1.0, R / np.sqrt(squared)))
            lo = float(np.max(angles - half))
            hi = float(np.min(angles + half))
            if lo > hi + 1e-10:
                return origin
            normal = np.array([-unit[1], unit[0]])
            def evaluate(theta):
                ray = math.cos(theta) * unit + math.sin(theta) * normal
                along = delta @ ray
                disc = np.maximum(0.0, R * R - cross(ray, delta)**2)
                distance = float(np.max(along - np.sqrt(disc)))
                return max(0.0151, distance + 2e-7), ray
            best_length, best_ray = evaluate(0.0)
            for _ in range(13):
                if hi - lo < 1e-7:
                    break
                left = (2 * lo + hi) / 3
                right = (lo + 2 * hi) / 3
                dl, rl = evaluate(left)
                dr, rr = evaluate(right)
                if dl < best_length:
                    best_length, best_ray = dl, rl
                if dr < best_length:
                    best_length, best_ray = dr, rr
                if dl <= dr:
                    hi = right
                else:
                    lo = left
            return np.clip(origin + best_length * best_ray, -30, 30)

        current_mean, current_bridge, current_length, *_ = self.stats(net.xy, net.links)
        cached_old = None
        rest = starts = ends = None

        def attempt(old, add, move=None, moves=()):
            nonlocal cached_old, rest, starts, ends
            nonlocal current_mean, current_bridge, current_length
            removed = tuple(sorted(old))
            if removed != cached_old:
                cached_old = removed
                rest = net.links.keys() - set(removed)
                starts = ends = None
            fresh = sorted({edge(a, b) for a, b in add if a != b} - rest)
            trial = net.xy
            if move is not None or moves:
                trial = list(trial)
                for u, point in moves:
                    trial[u] = point
                if move is not None:
                    trial[move[0]] = move[1]
            old_km = sum(math.dist(net.xy[a], net.xy[b]) for a, b in removed)
            new_km = sum(math.dist(trial[a], trial[b]) for a, b in fresh)
            saving = old_km - new_km
            if saving <= 0.00005:
                return 0.0
            if fresh:
                if starts is None:
                    es = np.asarray(sorted(rest), dtype=np.intp).reshape(-1, 2)
                    coords = np.asarray(net.xy)
                    starts, ends = coords[es[:, 0]], coords[es[:, 1]]
                for a, b in fresh:
                    if not clearance(trial[a], trial[b], starts, ends):
                        return 0.0
                for i, (a, b) in enumerate(fresh):
                    for c, d in fresh[:i]:
                        if not clearance(trial[a], trial[b], np.asarray([trial[c]]),
                                         np.asarray([trial[d]])):
                            return 0.0
            same_topology = tuple(fresh) == removed
            leaf_only = len(removed) == 1 and (
                (move is not None and same_topology and move[0] >= self.k and len(net.adj[move[0]]) == 1)
                or (not fresh and any(v >= self.k and len(net.adj[v]) == 1 for v in removed[0]))
            )
            trial_metrics = None

            def valid():
                nonlocal trial_metrics
                if leaf_only:
                    trial_metrics = current_mean, current_bridge, current_length - saving
                else:
                    trial_links = net.links if same_topology else rest | set(fresh)
                    trial_metrics = self.stats(trial, trial_links, cap=self.detour + EPS)[:3]
                mean, critical, length = trial_metrics
                return mean <= self.detour + EPS and critical <= self.bridge * length + EPS

            if not net.edit(removed, fresh, floor, move, validate=valid, moves=moves):
                return 0.0
            current_mean, current_bridge, current_length = trial_metrics
            if not same_topology:
                cached_old = None
            return saving

        def relax_junction_pairs():
            saved = 0.0
            for u, v in sorted(net.links):
                if (u < self.k or (u, v) not in net.links
                        or len(net.adj[u]) != 3 or len(net.adj[v]) != 3):
                    continue
                left = sorted(net.adj[u] - {v})
                right = sorted(net.adj[v] - {u})
                tails = left + right
                if len(set(tails)) != 4:
                    continue
                a, b, c, d = tails
                old = [(u, v), *(edge(u, w) for w in left), *(edge(v, w) for w in right)]
                cur_u, cur_v = net.xy[u], net.xy[v]
                before = sum(math.dist(net.xy[i], net.xy[j]) for i, j in old)
                proposals = []
                try_contraction = False
                for index, (i, j, k, l) in enumerate(((a, b, c, d), (a, c, b, d), (a, d, b, c))):
                    pa, pb, pc, pd = (net.xy[w] for w in (i, j, k, l))
                    x, y = (cur_u, cur_v) if index == 0 else ((pa + pb) * 0.5, (pc + pd) * 0.5)
                    for _ in range(12):
                        next_x = fermat_point(np.asarray([pa, pb, y]))
                        next_y = fermat_point(np.asarray([pc, pd, next_x]))
                        step = math.dist(x, next_x) + math.dist(y, next_y)
                        x, y = next_x, next_y
                        if step < 0.0001:
                            break
                    try_contraction |= math.dist(x, y) < 0.025
                    add = [(u, v), edge(u, i), edge(u, j), edge(v, k), edge(v, l)]
                    for fraction in ((1.0, 0.5, 0.2) if index == 0 else (1.0,)):
                        pu = cur_u + fraction * (x - cur_u)
                        pv = cur_v + fraction * (y - cur_v)
                        lengths = (math.dist(pu, pv), math.dist(pa, pu), math.dist(pb, pu),
                                   math.dist(pc, pv), math.dist(pd, pv))
                        if min(lengths) >= 0.015 and before - sum(lengths) > 0.001:
                            proposals.append((sum(lengths), add, ((u, pu), (v, pv))))
                if try_contraction:
                    points = np.asarray([net.xy[w] for w in tails])
                    point = geometric_goal(points, (cur_u + cur_v) * 0.5)
                    lengths = norm(points - point)
                    cost = float(lengths.sum())
                    if lengths.min() >= 0.015 and before - cost > 0.001:
                        proposals.append((cost, [edge(u, w) for w in tails], ((u, point),)))
                for _, add, moves in sorted(proposals, key=lambda item: item[0]):
                    gain = attempt(old, add, moves=moves)
                    if gain:
                        saved += gain
                        break
            return saved

        for sweep in range(sweeps):
            saved = 0.0
            vertices = [u for u in range(self.k, len(net.xy)) if net.adj[u]]
            if spur_only:
                vertices = [u for u in vertices if len(net.adj[u]) == 3
                            and any(v >= self.k and len(net.adj[v]) == 1 for v in net.adj[u])]
            def priority(u):
                points = np.asarray([net.xy[v] for v in sorted(net.adj[u])])
                here = net.xy[u]
                if len(points) == 1:
                    return (-math.dist(here, points[0]), u)
                goal = geometric_goal(points, here)
                return (float(norm(points - goal).sum() - norm(points - here).sum()), u)
            if sweep % 3 == 0 or spur_only:
                vertices.sort(key=priority)
            elif sweep % 3 == 1:
                vertices.reverse()
            if spur_only:
                vertices = vertices[:24]
            for u in vertices:
                ns = sorted(net.adj[u])
                if not ns:
                    continue
                old = [edge(u, v) for v in ns]
                cur_pt = net.xy[u]
                points = np.asarray([net.xy[v] for v in ns])
                before = float(norm(points - cur_pt).sum())
                if len(ns) <= 2:
                    add = [edge(*ns)] if len(ns) == 2 else []
                    gain = attempt(old, add)
                    if gain:
                        saved += gain
                        continue
                else:
                    contractions = []
                    for v in ns:
                        add = [edge(v, w) for w in ns if w != v and edge(v, w) not in net.links]
                        cost = sum(math.dist(net.xy[a], net.xy[b]) for a, b in add)
                        if cost < before - 0.00005:
                            contractions.append((cost, v, add))
                    contracted = False
                    for _, _, add in sorted(contractions):
                        gain = attempt(old, add)
                        if gain:
                            saved += gain
                            contracted = True
                            break
                    if contracted:
                        continue
                if len(ns) == 1:
                    endpoint = leaf_goal(u, ns[0])
                    if math.dist(endpoint, points[0]) < before - 0.00005:
                        gain = attempt(old, old, (u, endpoint))
                        if gain:
                            saved += gain
                            cur_pt = net.xy[u]
                            before = math.dist(cur_pt, points[0])
                    goal = points[0]
                    if before <= 0.0151:
                        continue
                else:
                    goal = geometric_goal(points, cur_pt)
                if before - float(norm(points - goal).sum()) <= 0.00005:
                    continue
                origin = cur_pt.copy()
                direction = goal - origin
                low, high = 0.0, 1.0
                for step in range(9 if len(ns) == 1 else 8):
                    fraction = 1.0 if step == 0 and len(ns) > 1 else 0.5 * (low + high)
                    point = np.clip(origin + fraction * direction, -30, 30)
                    lengths = norm(points - point)
                    if lengths.min() < 0.015:
                        high = fraction
                        continue
                    trial_length = float(lengths.sum())
                    if before - trial_length <= 0.00005:
                        break
                    gain = attempt(old, old, (u, point))
                    if gain:
                        saved += gain
                        cur_pt = net.xy[u]
                        before = trial_length
                        low = fraction
                        if fraction == 1.0:
                            break
                    else:
                        high = fraction
                if len(ns) == 1 or low == 1.0:
                    continue
                span = min(0.55, 0.7 * math.dist(goal, cur_pt))
                if span < 0.0005:
                    continue
                delta = points - cur_pt
                descent = (delta / norm(delta)[:, None]).sum(axis=0)
                size = math.hypot(*descent)
                if size < 1e-7:
                    continue
                unit = descent / size
                normal = np.array([-unit[1], unit[0]])
                cosine = 0.55 if sweep % 2 == 0 else 0.25
                lateral = math.sqrt(1.0 - cosine * cosine) * normal
                improved = False
                for sign in (1.0, -1.0) if sweep % 2 == 0 else (-1.0, 1.0):
                    ray = cosine * unit + sign * lateral
                    for fraction in (1.0, 0.4, 0.16):
                        point = np.clip(cur_pt + fraction * span * ray, -30, 30)
                        lengths = norm(points - point)
                        if lengths.min() < 0.015 or before - float(lengths.sum()) <= 0.00005:
                            continue
                        gain = attempt(old, old, (u, point))
                        if gain:
                            saved += gain
                            cur_pt = net.xy[u]
                            improved = True
                            break
                    if improved:
                        break
            if spur_only:
                continue
            if sweep % 2 == 0:
                saved += relax_junction_pairs()
            if sweep % 2 == 0 and sweep + 1 < sweeps:
                options = []
                for u, neighbors in enumerate(net.adj):
                    for a, b in combinations(sorted(neighbors), 2):
                        if edge(a, b) in net.links:
                            continue
                        points = np.asarray([net.xy[u], net.xy[a], net.xy[b]])
                        x, y = points[1] - points[0], points[2] - points[0]
                        dx, dy = math.hypot(*x), math.hypot(*y)
                        if min(dx, dy) < 0.045 or float(x @ y) <= -0.5 * dx * dy:
                            continue
                        point = fermat_point(points)
                        lengths = norm(points - point)
                        gain = dx + dy - float(lengths.sum())
                        if gain > 0.0005 and lengths.min() >= 0.015:
                            options.append((-gain, u, a, b, point))
                for _, u, a, b, point in sorted(options, key=lambda item: item[:4]):
                    old = [edge(u, a), edge(u, b)]
                    if any(e not in net.links for e in old):
                        continue
                    origin = net.xy[u]
                    endpoints = np.asarray([origin, net.xy[a], net.xy[b]])
                    before = math.dist(origin, endpoints[1]) + math.dist(origin, endpoints[2])
                    for fraction in (1.0, 0.55, 0.28):
                        junction = origin + fraction * (point - origin)
                        lengths = norm(endpoints - junction)
                        if lengths.min() < 0.015 or before - float(lengths.sum()) <= 0.0005:
                            continue
                        r = net.append(junction)
                        gain = attempt(old, [(u, r), (a, r), (b, r)])
                        if gain:
                            saved += gain
                            break
                        net.undo_append()
            if saved < 0.00025 and sweep >= 1:
                break

    def merge_spurs(self, net, floor):
        if not net.links or net.mass < floor - 1e-11:
            return 0.0
        mean, critical, total, *_ = self.stats(net.xy, net.links)
        if mean > self.detour + EPS or critical > self.bridge * total + EPS:
            return 0.0
        initial = total
        checks = 0
        for _ in range(2):
            changed = False
            leaves = []
            for u in range(self.k, len(net.xy)):
                if len(net.adj[u]) == 1:
                    r = next(iter(net.adj[u]))
                    leaves.append((-math.dist(net.xy[u], net.xy[r]), u))
            for _, u in sorted(leaves):
                if checks >= 420:
                    return initial - total
                if len(net.adj[u]) != 1:
                    continue
                r = next(iter(net.adj[u]))
                old = edge(r, u)
                p = np.asarray(net.xy)
                length = math.dist(p[r], p[u])
                if length < 0.06:
                    continue
                es = np.asarray(sorted(net.links.keys() - {old}), dtype=np.intp).reshape(-1, 2)
                if not len(es):
                    continue
                a, b = es.T
                starts, ends = p[a], p[b]
                t, feet = project(p[u], starts, ends)
                distances = norm(feet - p[u])
                sizes = norm(ends - starts)
                options = []
                seen = set()
                for j in np.argsort(distances, kind='stable'):
                    if distances[j] >= length - 0.0005:
                        break
                    v, w = int(a[j]), int(b[j])
                    if min(t[j], 1 - t[j]) * sizes[j] < 0.0151:
                        v = v if t[j] <= 0.5 else w
                        if v == r or v in seen:
                            continue
                        seen.add(v)
                        km = math.dist(p[u], p[v])
                        if 0.0151 <= km < length - 0.0005:
                            options.append((km - length, 0, v, v, None))
                    elif distances[j] >= 0.0151:
                        options.append((float(distances[j]) - length, 1, v, w, feet[j]))
                others = [v for v in range(self.k, len(net.xy))
                          if v != u and v != r and len(net.adj[v]) == 1]
                if others:
                    gaps = norm(p[others] - p[u])
                    for pos in np.argsort(gaps, kind='stable')[:12]:
                        v = others[pos]
                        s = next(iter(net.adj[v]))
                        if s == u:
                            continue
                        other_length = math.dist(p[s], p[v])
                        before = length + other_length
                        gap = float(gaps[pos])
                        if gap >= before - 0.0005:
                            continue
                        if v not in seen and 0.0151 <= gap < length - 0.0005:
                            options.append((gap - length, 0, v, v, None))
                            seen.add(v)
                        points = p[[s, v, u]]
                        junction = fermat_point(points)
                        for fraction in (1.0, 0.5):
                            point = p[v] + fraction * (junction - p[v])
                            arms = norm(points - point)
                            cost = float(arms.sum())
                            if arms.min() >= 0.0151 and cost < before - 0.0005:
                                options.append((cost - before, 2, v, s, point))
                for delta, kind, v, w, point in sorted(options, key=lambda item: item[:4])[:18]:
                    if checks >= 420:
                        return initial - total
                    if critical > self.bridge * (total + delta) + EPS:
                        continue
                    if kind == 0:
                        remove = (old,)
                        add = (edge(u, v),)
                        segments = ((p[u], p[v]),)
                        left, right = starts, ends
                    else:
                        host = edge(v, w)
                        remove = (old, host)
                        mask = (a != host[0]) | (b != host[1])
                        left, right = starts[mask], ends[mask]
                        h = len(net.xy)
                        add = (edge(u, h), edge(v, h), edge(w, h))
                        segments = ((p[u], point), (p[v], point), (p[w], point))
                    checks += 1
                    clean = True
                    for x, y in segments:
                        if not clearance(x, y, left, right):
                            clean = False
                            break
                        left = np.vstack((left, x))
                        right = np.vstack((right, y))
                    if not clean:
                        continue
                    if kind:
                        net.append(point)
                    trial = (net.links.keys() - set(remove)) | set(add)
                    metrics = None

                    def valid():
                        nonlocal metrics
                        metrics = self.stats(net.xy, trial, cap=self.detour + EPS)[:3]
                        d, cut, km = metrics
                        return (km < total - 0.0005 and d <= self.detour + EPS
                                and cut <= self.bridge * km + EPS)

                    if net.edit(remove, add, floor, validate=valid):
                        mean, critical, total = metrics
                        changed = True
                        break
                    if kind:
                        net.undo_append()
            if not changed:
                break
        return initial - total

    def compress_pairs(self, net, floor, rounds):
        for _ in range(rounds):
            p = np.asarray(net.xy)
            es = np.asarray(sorted(net.links), dtype=np.intp).reshape(-1, 2)
            if len(es) < 3:
                break
            a, b = es.T
            lengths = norm(p[a] - p[b])
            _, _, _, _, _, bridges = self.stats(p, net.links)
            pool = [tuple(map(int, es[i])) for i in top(lengths, len(es))
                    if lengths[i] > 1.6 and tuple(es[i]) not in bridges][:32]
            if len(pool) < 2:
                break
            sizes = {e: float(norm(p[e[0]] - p[e[1]])) for e in pool}
            unique = {e: net.links[e][net.count[net.links[e]] == 1] for e in pool}
            losses = {e: float(self.pop.w[unique[e]].sum()) for e in pool}
            candidates = []
            for e, f in combinations(pool, 2):
                if max(sizes[e], sizes[f]) < 5.0:
                    continue
                endpoints = sorted(set(e + f))
                required = set()
                impossible = False
                for u in endpoints:
                    degree = len(net.adj[u]) - int(u in e) - int(u in f)
                    if u < self.k and degree == 0:
                        impossible = True
                        break
                    if degree == 1 and u < self.k:
                        required.add(u)
                if impossible or len(required) > 2:
                    continue
                for x, y in combinations(endpoints, 2):
                    link = (x, y)
                    if link in net.links or not required.issubset(link):
                        continue
                    km = float(norm(p[x] - p[y]))
                    saving = sizes[e] + sizes[f] - km
                    if km < 0.08 or saving < 0.32:
                        continue
                    merit = saving - 420 * (losses[e] + losses[f])
                    candidates.append((-merit, -saving, e, f, link))
            accepted = False
            cache = {}
            checks = 0
            for _, _, e, f, link in sorted(candidates)[:160]:
                x, y = link
                if link not in cache:
                    cache[link] = self.pop.hits(p[x], p[y])
                hits = cache[link]
                gain = float(self.pop.w[hits[net.count[hits] == 0]].sum())
                shared = np.intersect1d(net.links[e], net.links[f], assume_unique=True)
                shared = shared[net.count[shared] == 2]
                lost = np.concatenate((unique[e], unique[f], shared))
                lost = np.setdiff1d(lost, hits, assume_unique=True)
                if net.mass + gain - float(self.pop.w[lost].sum()) < floor - 1e-11:
                    continue
                mask = ~(((a == e[0]) & (b == e[1])) | ((a == f[0]) & (b == f[1])))
                if not clearance(p[x], p[y], p[a[mask]], p[b[mask]]):
                    continue
                trial = (net.links.keys() - {e, f}) | {link}
                checks += 1
                if self.feasible(p, trial) and net.edit((e, f), (link,), floor):
                    accepted = True
                    break
                if checks >= 32:
                    break
            if not accepted:
                break

    def compress_shared_trunks(self, net, floor, rounds):
        for _ in range(rounds):
            p = np.asarray(net.xy)
            es = np.asarray(sorted(net.links), dtype=np.intp).reshape(-1, 2)
            a, b = es.T
            vectors = p[b] - p[a]
            lengths = norm(vectors)
            _, _, _, _, _, bridges = self.stats(p, net.links)
            pool = [i for i in top(lengths, len(es))
                    if lengths[i] > 5.0 and tuple(es[i]) not in bridges][:32]
            pairs = []
            for i, j in combinations(pool, 2):
                u, v = map(int, es[i])
                w, z = map(int, es[j])
                if len({u, v, w, z}) != 4:
                    continue
                dot = float(vectors[i] @ vectors[j])
                if abs(dot) < 0.75 * lengths[i] * lengths[j]:
                    continue
                if dot < 0:
                    w, z = z, w
                left, right = p[[u, w]], p[[v, z]]
                gaps = norm(left - right[::-1])
                max_gap = max(math.dist(*left), math.dist(*right))
                if max_gap > 0.85 * min(lengths[i], lengths[j]):
                    continue
                x, y = left.mean(axis=0), right.mean(axis=0)
                before = float(lengths[i] + lengths[j])
                midpoint_saving = before - 2 * max_gap + abs(math.dist(*left) - math.dist(*right)) - math.dist(x, y)
                if midpoint_saving > -1.0:
                    pairs.append((midpoint_saving, int(i), int(j), u, v, w, z, x, y, before))

            proposals = []
            for _, i, j, u, v, w, z, x, y, before in sorted(pairs, key=lambda item: (-item[0], item[1], item[2]))[:16]:
                for _ in range(7):
                    x = fermat_point(np.array([p[u], p[w], y]))
                    y = fermat_point(np.array([p[v], p[z], x]))
                junctions = np.array([x, y])
                variants = [junctions]
                for s, t in ((u, v), (w, z)):
                    _, feet = project(junctions, p[s], p[t])
                    variants.append(junctions + 0.55 * (feet - junctions))
                for points in variants:
                    x, y = points
                    km = norm(np.array([p[u] - x, p[w] - x, p[v] - y, p[z] - y, x - y]))
                    saving = before - float(km.sum())
                    if km.min() >= 0.12 and saving >= 0.30:
                        proposals.append((saving, i, j, u, v, w, z, points))

            accepted = False
            for _, i, j, u, v, w, z, points in sorted(proposals, key=lambda item: (-item[0], item[1], item[2])):
                x, y = points
                mask = (np.arange(len(es)) != i) & (np.arange(len(es)) != j)
                starts, ends = p[a[mask]], p[b[mask]]
                for start, end in ((p[u], x), (p[w], x), (p[v], y), (p[z], y), (x, y)):
                    if not clearance(start, end, starts, ends):
                        break
                    starts = np.vstack((starts, start))
                    ends = np.vstack((ends, end))
                else:
                    r, s = net.append(x), net.append(y)
                    remove = (tuple(es[i]), tuple(es[j]))
                    trunk = edge(r, s)
                    add = {edge(u, r), edge(w, r), edge(v, s), edge(z, s), trunk}
                    trial = (net.links.keys() - set(remove)) | add

                    def valid():
                        mean, critical, length, _, _, trial_bridges = self.stats(
                            net.xy, trial, cap=self.detour + EPS)
                        return (mean <= self.detour + EPS and critical <= self.bridge * length + EPS
                                and trunk not in trial_bridges)

                    if net.edit(remove, add, floor, validate=valid):
                        accepted = True
                        break
                    net.undo_append()
                    net.undo_append()
            if not accepted:
                break

    def exchange(self, net, floor, attempts):
        self.compress_pairs(net, floor, 2 if attempts <= 3 else 3)
        self.compress_shared_trunks(net, floor, 1 if attempts <= 3 else 2)
        for _ in range(attempts):
            p = np.asarray(net.xy)
            es = np.asarray(sorted(net.links), dtype=np.intp)
            a, b = es.T
            lengths = norm(p[a] - p[b])
            active = np.unique(es)
            _, _, _, dist, _, _ = self.stats(p, net.links, full=True)
            t, feet = project(p[active, None, :], p[a][None, :, :], p[b][None, :, :])
            km = norm(feet - p[active, None, :])
            route = np.minimum(dist[np.ix_(active, a)] + t * lengths, dist[np.ix_(active, b)] + (1 - t) * lengths)
            i, j = np.nonzero((km > 0.08) & (km < 6.5) & (route > 1.8 * km + 1.2))
            preference = np.minimum(route[i, j] - km[i, j], 32) / (km[i, j] + 0.7)**0.87
            options, seen = [], set()
            for pos in top(preference, 130):
                x, y = int(i[pos]), int(j[pos])
                u, v, w = int(active[x]), int(a[y]), int(b[y])
                point = feet[x, y]
                if t[x, y] < EPS or t[x, y] > 1 - EPS:
                    v = v if t[x, y] < 0.5 else w
                    w = v
                key = (edge(u, v),) if v == w else (u, v, w)
                if key in seen or (v == w and edge(u, v) in net.links):
                    continue
                seen.add(key)
                options.append((u, v, w, point, float(km[x, y])))
                if len(options) == 17:
                    break
            removals = top(lengths, 16)
            accepted = False
            for u, v, w, point, km0 in options:
                hits = self.pop.hits(p[u], point)
                for eid in removals:
                    if lengths[eid] < km0 + 0.24:
                        break
                    removed = tuple(es[eid])
                    if removed == (v, w) or net.mass + net.marginal(net.links[removed], hits) < floor - 1e-10:
                        continue
                    mask = np.arange(len(es)) != eid
                    if not clearance(p[u], point, p[a[mask]], p[b[mask]]):
                        continue
                    if v == w:
                        gone, added = [removed], [edge(u, v)]
                    else:
                        r = net.append(point)
                        gone, added = [removed, (v, w)], [edge(u, r), edge(v, r), edge(w, r)]
                    if self.feasible(net.xy, (net.links.keys() - set(gone)) | set(added)) and net.edit(gone, added, floor):
                        accepted = True
                        break
                    if v != w:
                        net.undo_append()
                if accepted:
                    break
            if not accepted:
                break


    def drop_and_recover(self, net, floor, max_trials=14):
        if max_trials <= 0 or not net.links or net.mass < floor - 1e-11:
            return net
        mean, critical, total, _, _, bridges = self.stats(net.xy, net.links)
        if mean > self.detour + EPS or critical > self.bridge * total + EPS:
            return net
        def longest(current):
            return iter(sorted((-math.dist(current.xy[a], current.xy[b]), (a, b))
                               for a, b in current.links))

        order = longest(net)
        trials = 0
        attempted = set()
        while trials < max_trials:
            item = next(order, None)
            if item is None or item[0] > -0.50:
                break
            neg_km, e = item
            if e in attempted:
                continue
            a, b = e
            leaf = any(u >= self.k and len(net.adj[u]) == 1 for u in e)
            if e in bridges and not leaf:
                continue
            ids = net.links[e]
            loss = float(self.pop.w[ids[net.count[ids] == 1]].sum())
            deficit = floor - (net.mass - loss)
            if deficit > 0.018 + 1e-11:
                continue
            remaining_links = net.links.keys() - {e}
            if not remaining_links:
                continue
            if leaf:
                d, cut, km = mean, critical, total + neg_km
            else:
                d, cut, km = self.stats(net.xy, remaining_links, cap=self.detour + EPS)[:3]
            if d > self.detour + EPS or cut > self.bridge * km + EPS:
                continue
            trials += 1
            attempted.add(e)
            trial = Network(self.pop, net.xy, ())
            trial.adj = [neighbors.copy() for neighbors in net.adj]
            trial.links = net.links.copy()
            trial.count = net.count.copy()
            trial.mass = net.mass
            trial.edit([e], [])
            if trial.mass < floor - 1e-11:
                repair_budget = total - km - 0.25
                if repair_budget < 0.0151:
                    continue
                steps = min(5, 1 + int((repair_budget + 1e-10) / 0.0151))
                cover(trial, floor, max_steps=steps, budget=repair_budget)
            if trial.mass < floor - 1e-11:
                continue
            if deficit > 1e-11:
                self.polish_geometry(trial, floor, 1, spur_only=True)
            xy, links = planarize(trial.xy, trial.links, self.k)
            rounded = [np.array([round(float(x), 9) for x in point]) for point in xy]
            candidate = Network(self.pop, rounded, links)
            if candidate.mass < floor - 1e-11:
                continue
            d, cut, km, _, _, new_bridges = self.stats(
                candidate.xy, candidate.links, cap=self.detour + EPS)
            if (km > total - 0.25 or d > self.detour + EPS
                    or cut > self.bridge * km + EPS):
                continue
            coords = np.asarray(candidate.xy)
            moved = set(np.flatnonzero(norm(coords[:len(net.xy)] - np.asarray(net.xy)) > 1e-8))
            unchanged = sorted((u, v) for u, v in candidate.links.keys() & remaining_links
                               if u not in moved and v not in moved)
            fresh = sorted(candidate.links.keys() - set(unchanged))
            es = np.asarray(unchanged, dtype=np.intp).reshape(-1, 2)
            starts, ends = coords[es[:, 0]], coords[es[:, 1]]
            for u, v in fresh:
                if not clearance(coords[u], coords[v], starts, ends):
                    break
                starts = np.vstack((starts, coords[u]))
                ends = np.vstack((ends, coords[v]))
            else:
                net = candidate
                mean, critical, total, bridges = d, cut, km, new_bridges
                order = longest(net)
        return net


def cover(net, target, max_steps=680, budget=math.inf):
    if net.mass >= target or not len(net.pop.xy) or not net.links:
        return
    centers, disks = net.pop.centers()
    recovering = math.isfinite(budget)
    if recovering:
        if budget < 0.0151:
            return
        starts, ends = net.geometry()
        samples = []
        for a, b in zip(starts, ends):
            n = max(1, math.ceil(math.dist(a, b) / 0.65))
            samples.append(np.linspace(a, b, n + 1))
        tree = cKDTree(np.vstack(samples))
        missing = np.flatnonzero(net.count == 0)
        radius = math.hypot(budget + R, 0.325) + EPS
        # Every affordable repair stays within budget of the original track.
        # Include all uncovered people in that envelope, even outside the box.
        gaps = tree.query(net.pop.xy[missing], k=1, distance_upper_bound=radius + EPS)[0]
        reachable_mass = float(net.pop.w[missing[gaps <= radius + EPS]].sum())
        if reachable_mass + 1e-10 < target - net.mass:
            return
        gain = disks @ (net.pop.w * (net.count == 0))
        valid = np.flatnonzero(gain > 1e-12)
        if not len(valid):
            return
        approx = tree.query(centers[valid], k=1, distance_upper_bound=radius + EPS)[0]
        reachable = approx <= math.hypot(budget + R, 0.325) + EPS
        valid, approx = valid[reachable], approx[reachable]
        if not len(valid):
            return
        capped = np.minimum(gain[valid], target - net.mass)
        approach = np.maximum(0.0151, approx - R)
        pool = np.unique(np.r_[valid[top(gain[valid] / (approx + 0.28), 260)],
                               valid[top(capped / (approx + 0.12), 220)],
                               valid[top(capped / (approach + 0.16), 160)],
                               valid[top(gain[valid], 80)]])
        centers, disks = centers[pool], disks[pool]
        # Include isolated uncovered points whose coverage disks nearly touch track.
        if len(missing):
            points = np.clip(net.pop.xy[missing], -30, 30)
            gap = gaps.copy()
            clipped = np.any(points != net.pop.xy[missing], axis=1)
            if clipped.any():
                gap[clipped] = tree.query(points[clipped], k=1, distance_upper_bound=radius + EPS)[0]
            eligible = np.flatnonzero(gap <= radius)
            if len(eligible):
                cost = np.maximum(0.0151, gap[eligible] - R)
                weight = np.minimum(net.pop.w[missing[eligible]], target - net.mass)
                chosen = eligible[top(weight / (cost + 0.035), 120)]
                extra = points[chosen]
                rows = net.pop.tree.query_ball_point(extra, R - 0.0001, return_sorted=True)
                ptr = np.r_[0, np.cumsum([len(row) for row in rows])]
                cols = np.fromiter((j for row in rows for j in row), dtype=np.intp, count=int(ptr[-1]))
                extra_disks = csr_matrix((np.ones(len(cols)), cols, ptr),
                                         shape=(len(extra), len(net.pop.w)))
                from scipy.sparse import vstack
                centers = np.vstack((centers, extra))
                disks = vstack((disks, extra_disks), format='csr')
    # Coverage only grows during this search. Empty disks cannot become useful.
    initial_gain = disks @ (net.pop.w * (net.count == 0))
    active = np.flatnonzero(initial_gain > 1e-12)
    if not len(active):
        return
    centers, disks = centers[active], disks[active]
    initial_gain = initial_gain[active]
    cx, cy = centers[:, 0], centers[:, 1]
    center_tree = None if recovering else cKDTree(centers)
    ridge_cells = np.floor((centers + 30.0) / 0.62).astype(np.int32)
    ridge_cells = ridge_cells[:, 0] * 128 + ridge_cells[:, 1]
    best_distance = np.full(len(centers), np.inf)
    nearest = np.zeros(len(centers), dtype=np.intp)
    parameter = np.zeros(len(centers))
    runs = []
    weights = net.pop.w
    first_mask = np.zeros(len(weights), dtype=bool)
    disk_ptr, disk_ids = disks.indptr, disks.indices
    residual = np.zeros_like(weights)

    def ray_profile(origin, unit, hits, reach):
        delta = net.pop.xy[hits] - origin
        lateral = cross(unit, delta)
        arrival = np.maximum(0.0, delta @ unit - np.sqrt(np.maximum(0.0, R * R - lateral * lateral)))
        order = np.argsort(arrival, kind='stable')
        arrival = arrival[order]
        lengths = np.clip(arrival + 0.00022, 0.0151, reach)
        cumulative = np.cumsum(weights[hits[order]])
        # A buffered endpoint can reach several population points at once.
        last = np.searchsorted(arrival, lengths + 1e-12, side='right') - 1
        masses = cumulative[np.maximum(last, 0)]
        keep = np.r_[True, lengths[1:] > lengths[:-1] + 1e-12]
        return lengths[keep], masses[keep]

    def shortlist(values, count):
        if len(values) <= 3 * count:
            return top(values, count)
        boundary = np.partition(values, len(values) - count)[len(values) - count]
        above = np.flatnonzero(values > boundary)
        ties = np.flatnonzero(values == boundary)[:count - len(above)]
        chosen = np.concatenate((above, ties))
        return chosen[top(values[chosen], count)]

    def second_hits(mid, second, uncovered):
        # One batched spatial query for all second legs. Each enclosing
        # ball contains the complete R-neighborhood of its segment.
        endpoints = centers[second]
        radii = R + 0.5 * norm(endpoints - mid) + EPS
        rows = net.pop.tree.query_ball_point(0.5 * (endpoints + mid), radii,
                                             return_sorted=True)
        counts = np.fromiter(map(len, rows), dtype=np.intp, count=len(rows))
        if not counts.sum():
            return [np.empty(0, dtype=np.intp)] * len(second)
        ids = np.fromiter((j for row in rows for j in row), dtype=np.intp,
                          count=int(counts.sum()))
        use = uncovered[ids] & ~first_mask[ids]
        leg = np.repeat(np.arange(len(second)), counts)[use]
        ids = ids[use]
        reverse = ((endpoints[:, 0] < mid[0]) |
                   ((endpoints[:, 0] == mid[0]) & (endpoints[:, 1] < mid[1])))
        origins = np.where(reverse[:, None], endpoints, mid)
        vectors2 = np.where(reverse[:, None], mid, endpoints) - origins
        dx, dy = vectors2[:, 0], vectors2[:, 1]
        squared = dx * dx + dy * dy
        x = net.pop.xy[ids, 0] - origins[leg, 0]
        y = net.pop.xy[ids, 1] - origins[leg, 1]
        t = np.minimum(1.0, np.maximum(0.0, (x * dx[leg] + y * dy[leg]) / squared[leg]))
        x -= t * dx[leg]
        y -= t * dy[leg]
        inside = x * x + y * y <= R * R + 1e-12
        ids = ids[inside]
        boundaries = np.bincount(leg[inside], minlength=len(second)).cumsum()
        return [ids[lo:hi] for lo, hi in zip([0, *boundaries[:-1]], boundaries)]

    def register(a, b):
        index = len(runs)
        runs.append((a, b, []))
        x, y = net.xy[a]
        dx, dy = net.xy[b] - net.xy[a]
        rx, ry = cx - x, cy - y
        t = np.minimum(1.0, np.maximum(0.0, (rx * dx + ry * dy) / max(dx * dx + dy * dy, 1e-24)))
        rx -= t * dx
        ry -= t * dy
        sq = rx * rx + ry * ry
        use = sq < best_distance - 1e-12
        best_distance[use], nearest[use], parameter[use] = sq[use], index, t[use]

    for a, b in sorted(net.links):
        register(a, b)
    fallback = None
    initial_budget = budget

    def completed_repair(choice, second=None):
        xy = list(net.xy)
        links = set(net.links)
        divisions = {}
        choices = (choice,) if second is None else (choice, second)
        for _, i, start, end, t in choices:
            host = int(nearest[i])
            a, b, original = runs[host]
            division = divisions.setdefault(host, list(original))
            if t <= EPS:
                root = a
            elif t >= 1 - EPS:
                root = b
            else:
                root = next((u for s, u in division if abs(s - t) < EPS), None)
                if root is None:
                    root = len(xy)
                    xy.append(start)
                    division.append((t, root))
            leaf = len(xy)
            xy.append(end)
            links.add(edge(root, leaf))
        for index, (u, v, original) in enumerate(runs):
            splits = divisions.get(index, original)
            if splits:
                chain = [u] + [node for _, node in sorted(splits)] + [v]
                links.remove(edge(u, v))
                links.update(edge(x, y) for x, y in zip(chain, chain[1:]))
        return Network(net.pop, xy, sorted(links))

    for recovery_step in range(max_steps):
        remaining = target - net.mass
        if remaining <= (1e-11 if recovering else 1e-10) or budget < 0.0151:
            break
        uncovered = net.count == 0
        np.multiply(weights, uncovered, out=residual)
        gain = initial_gain if recovery_step == 0 else disks @ residual
        distance = np.sqrt(best_distance)
        ids = np.flatnonzero((gain > 1e-12) & (distance > 1e-5))
        if not len(ids):
            break
        selected = {}
        reserve = {}
        if recovering:
            ids = ids[distance[ids] <= budget + R + EPS]
            if not len(ids):
                break
            capped = np.minimum(gain[ids], remaining)
            approach = np.maximum(0.0151, distance[ids] - R)
            for priority in (capped / (distance[ids] + 0.08),
                             capped / (approach + 0.14)):
                cells = set()
                for pos in top(priority, 96):
                    i = int(ids[pos])
                    cell = tuple(np.floor(centers[i] / 0.40).astype(int))
                    if cell in cells:
                        continue
                    cells.add(cell)
                    selected[i] = None
                    if len(cells) >= 10:
                        break
        for offset, exponent in ((0.34, 1.0), (1.1, 0.77), (0.09, 1.0)):
            priority = gain[ids] / (distance[ids] + offset)**exponent
            order = ids[shortlist(priority, 180)]
            ridges = []
            cells = set()
            for i in order:
                point = centers[i]
                if len(ridges) < 7 and all(math.dist(point, other) >= 1.85 for other in ridges):
                    ridges.append(point)
                    selected[int(i)] = None
                cell = int(ridge_cells[i])
                if cell not in cells:
                    cells.add(cell)
                    if len(cells) <= 7:
                        selected[int(i)] = None
                    elif len(cells) <= 24:
                        reserve[int(i)] = None
                if len(ridges) >= 7 and len(cells) >= 24:
                    break
        if not recovering:
            # Combine frontier efficiency with broader, high-mass ridge candidates.
            frontier = np.maximum(0.08, distance[ids] - 0.62 * R)
            capped = np.minimum(gain[ids], remaining)
            for priority, spacing, limit in ((capped / (frontier + 0.46)**0.88, 1.15, 6),
                                             (capped / (distance[ids] + 1.35)**0.58, 1.55, 4)):
                ridges = []
                seen_cells = set()
                for i in ids[shortlist(priority, 192)]:
                    cell = int(ridge_cells[i])
                    if cell in seen_cells:
                        continue
                    seen_cells.add(cell)
                    point = centers[i]
                    if all(math.dist(point, other) >= spacing for other in ridges):
                        ridges.append(point)
                        selected[int(i)] = None
                        if len(ridges) == limit:
                            break
        starts, ends = net.geometry()
        vectors = ends - starts
        sizes = norm(vectors)
        best = None
        finishing = None
        repair_rays = []
        best_ray_rate = 0.0
        corridor_seeds = []
        bend = None
        preferred = len(selected)
        selected.update(reserve)
        for index, i in enumerate(selected):
            if index == preferred and best is not None and (not recovering or finishing is not None):
                break
            a, b, division = runs[nearest[i]]
            t0 = float(parameter[i])
            start = net.xy[a] + t0 * (net.xy[b] - net.xy[a])
            reach = float(distance[i])
            if recovering:
                host_length = math.dist(net.xy[a], net.xy[b])
                anchors = [(0.0, a), (1.0, b), *division]
                snap, node = min(anchors, key=lambda item: (abs(item[0] - t0), item[1]))
                if abs(snap - t0) * host_length < 0.0151:
                    t0 = snap
                    start = net.xy[node]
                    reach = math.dist(centers[i], start)
                if reach < 0.0151 or reach > budget + R + EPS:
                    continue
            if reach < 0.0151:
                continue
            unit = (centers[i] - start) / reach
            h = net.pop.hits(start, centers[i])
            h = h[uncovered[h]]
            if not len(h):
                continue
            lengths, masses = ray_profile(start, unit, h, reach)
            if recovering and reach > budget and budget >= 0.0151:
                endpoint = np.clip(start + budget * unit, -30, 30)
                actual = net.pop.hits(start, endpoint)
                affordable_mass = float(residual[actual].sum())
                keep = lengths < budget - 1e-12
                lengths = np.r_[lengths[keep], budget]
                masses = np.r_[masses[keep], affordable_mass]
            if not recovering:
                score = (np.minimum(masses, remaining) + 0.035 * np.maximum(0, masses - remaining)) / (lengths + 0.35)**0.94
            if recovering:
                covered = np.minimum(masses, remaining)
                finish = masses >= remaining - 1e-11
                affordable = lengths <= budget + 1e-12
                score = np.where(affordable,
                                 covered * (1.0 + 0.18 * finish) / (lengths + 0.075), 0.0)
                # Retain complementary partial repairs before greedy selection.
                if recovery_step == 0:
                    partial = np.flatnonzero(affordable & ~finish & (masses > 1e-12)
                                             & (lengths <= budget - 0.0151))
                    if len(partial):
                        picks = {int(partial[np.argmax(score[partial])]), int(partial[-1])}
                        for fraction in (0.35, 0.60, 0.82):
                            pos = int(np.searchsorted(masses[partial], fraction * remaining))
                            if pos < len(partial):
                                picks.add(int(partial[pos]))
                        for j in sorted(picks):
                            length = float(lengths[j])
                            repair_rays.append((float(masses[j]), length, i, start,
                                                np.clip(start + length * unit, -30, 30), t0))
                # Keep the shortest complete repair independently of greedy merit.
                complete = np.flatnonzero(finish & affordable)
                if len(complete):
                    length = float(lengths[complete[0]])
                    if finishing is None or length < finishing[0] - 1e-12:
                        end = np.clip(start + length * unit, -30, 30)
                        if clearance(start, end, starts, ends):
                            actual = net.pop.hits(start, end)
                            restored = float(net.pop.w[actual[uncovered[actual]]].sum())
                            if restored >= remaining - 1e-11:
                                finishing = (length, i, start, end, t0)
            if not recovering:
                # Compare bends against the best feasible useful gain per km on every sampled ray.
                rates = np.minimum(masses, remaining) / lengths
                contenders = np.flatnonzero(rates > best_ray_rate + 1e-15)
                if len(contenders):
                    for j in contenders[top(rates[contenders], len(contenders))]:
                        if rates[j] <= best_ray_rate + 1e-15:
                            break
                        endpoint = np.clip(start + lengths[j] * unit, -30, 30)
                        if clearance(start, endpoint, starts, ends):
                            actual = net.pop.hits(start, endpoint)
                            rate = min(remaining, float(residual[actual].sum())) / math.dist(start, endpoint)
                            best_ray_rate = max(best_ray_rate, rate)
                if reach >= 0.18 and remaining > 0.00015:
                    peak = int(np.argmax(score))
                    shoulder = int(np.searchsorted(masses, 0.72 * min(remaining, float(masses[-1]))))
                    corridor_seeds.append((float(score[peak]), int(i), start, t0, unit, reach,
                                           float(lengths[peak]), float(lengths[shoulder])))
            if best is not None and float(np.max(score)) <= best[0]:
                continue
            relative = starts - start
            along = vectors @ unit
            parallel = (sizes >= 0.10) & (np.abs(along) >= 0.94 * sizes)
            positions = relative[parallel] @ unit
            along = along[parallel]
            lower = np.maximum(0, np.minimum(positions, positions + along))
            upper = np.maximum(positions, positions + along)
            lanes = cross(unit, relative[parallel])
            slopes = cross(unit, vectors[parallel]) / along
            for j in top(score, 4):
                best_score = best[0] if best is not None else 0.0
                if score[j] <= best_score:
                    break
                length = lengths[j]
                high = np.minimum(length, upper)
                shared = np.maximum(0, high - lower)
                separation = np.abs(lanes + slopes * (0.5 * (lower + high) - positions))
                crowding = float(np.max(shared * np.maximum(0, 1 - separation / 1.85), initial=0))
                merit = float(score[j]) / (1 + 0.34 * crowding / length)
                if merit <= best_score:
                    continue
                end = np.clip(start + length * unit, -30, 30)
                if clearance(start, end, starts, ends):
                    best = (merit, i, start, end, t0)
        if not recovering and corridor_seeds:
            # Search a bounded, spatially diverse set of first legs.
            seeds = []
            for seed in sorted(corridor_seeds, key=lambda item: (-item[0], item[1])):
                if all(math.dist(centers[seed[1]], centers[other[1]]) >= 0.85 for other in seeds):
                    seeds.append(seed)
                    if len(seeds) == 7:
                        break
            winning_rate = best_ray_rate
            for _, i, start, t0, unit, reach, peak_length, shoulder_length in seeds:
                if remaining <= winning_rate * (min(peak_length, shoulder_length, reach) + 0.0151):
                    continue
                c1 = centers[i]
                nearby = np.asarray(center_tree.query_ball_point(c1, 2.5, return_sorted=True), dtype=np.intp)
                nearby = nearby[gain[nearby] > 1e-12]
                if not len(nearby):
                    continue
                offsets = centers[nearby] - c1
                gaps = norm(offsets)
                keep = (gaps >= 0.60) & ((offsets @ unit) >= -0.40 * gaps)
                nearby, gaps = nearby[keep], gaps[keep]
                if not len(nearby):
                    continue
                # Retain both efficient neighbors and dense, farther clusters.
                priority = gain[nearby] / (gaps + 0.38)**0.72
                pool = np.unique(np.r_[nearby[shortlist(priority, 36)],
                                       nearby[shortlist(gain[nearby], 20)]])
                mids = []
                for length in (peak_length, shoulder_length, reach):
                    if length >= 0.0151 and all(abs(length - old) >= 0.085 for old in mids):
                        mids.append(length)
                for first_km in mids:
                    if remaining <= winning_rate * (first_km + 0.0151):
                        continue
                    mid = np.clip(start + first_km * unit, -30, 30)
                    if not clearance(start, mid, starts, ends):
                        continue
                    first = net.pop.hits(start, mid)
                    first = first[uncovered[first]]
                    if not len(first):
                        continue
                    first_gain = float(weights[first].sum())
                    if first_gain >= remaining - 1e-11:
                        continue
                    first_mask[first] = True
                    # Rank disks by population still uncovered after this precise first leg.
                    residual[first] = 0.0
                    spans = norm(centers[pool] - mid)
                    cosine = ((centers[pool] - mid) @ unit) / np.maximum(spans, 1e-12)
                    eligible = (spans >= 0.10) & (cosine >= -0.25) & (cosine <= 0.9995)
                    candidates = pool[eligible]
                    spans = spans[eligible]
                    if not len(candidates):
                        residual[first] = weights[first]
                        first_mask[first] = False
                        continue
                    extra = np.fromiter((residual[disk_ids[disk_ptr[q]:disk_ptr[q + 1]]].sum()
                                         for q in candidates), dtype=float, count=len(candidates))
                    residual[first] = weights[first]
                    merit = np.minimum(remaining - first_gain, extra) / (spans + 0.24)**0.86
                    second = []
                    for pos in top(merit, len(merit)):
                        if merit[pos] <= 1e-15:
                            break
                        q = int(candidates[pos])
                        if all(math.dist(centers[q], centers[r]) >= 0.48 for r in second):
                            second.append(q)
                            if len(second) == 4:
                                break
                    batches = second_hits(mid, second, uncovered) if second else ()
                    for q, h2 in zip(second, batches):
                        if not len(h2):
                            continue
                        # Even collecting every hit at minimum length must win.
                        upper_gain = min(remaining, first_gain + float(weights[h2].sum()))
                        if upper_gain + 1e-13 <= winning_rate * (first_km + 0.0151):
                            continue
                        c2 = centers[q]
                        direction = c2 - mid
                        span = math.hypot(*direction)
                        direction /= span
                        lengths2, masses2 = ray_profile(mid, direction, h2, span)
                        combined = first_gain + masses2
                        total_km = first_km + lengths2
                        rates2 = np.minimum(combined, remaining) / total_km
                        contenders = np.flatnonzero(rates2 > winning_rate + 1e-15)
                        if not len(contenders):
                            continue
                        for j in contenders[top(rates2[contenders], min(5, len(contenders)))]:
                            if rates2[j] <= winning_rate + 1e-15:
                                break
                            end2 = np.clip(mid + lengths2[j] * direction, -30, 30)
                            if not clearance(mid, end2, starts, ends):
                                continue
                            if not clearance(mid, end2, start[None, :], mid[None, :]):
                                continue
                            actual = net.pop.hits(mid, end2)
                            actual = actual[uncovered[actual] & ~first_mask[actual]]
                            if not len(actual):
                                continue
                            useful = min(remaining, first_gain + float(weights[actual].sum()))
                            actual_rate = useful / (math.dist(start, mid) + math.dist(mid, end2))
                            if actual_rate > winning_rate + 1e-15:
                                winning_rate = actual_rate
                                best = (actual_rate, i, start, end2, t0)
                                bend = mid
                                break
                    first_mask[first] = False
        if recovering:
            spent = initial_budget - budget
            if finishing is not None:
                cost = spent + math.dist(finishing[2], finishing[3])
                if fallback is None or cost < fallback[0] - 1e-10:
                    repair = completed_repair(finishing)
                    if repair.mass >= target - 1e-11:
                        fallback = (cost, repair)
            if repair_rays:
                # Bound the pair search while retaining a range of coverage gains.
                ranked = sorted(repair_rays, key=lambda r: (-r[0] / (r[1] + 0.055), r[1], r[2]))
                pool = {}
                for ray in ranked[:18] + sorted(repair_rays, key=lambda r: (-r[0], r[1], r[2]))[:10]:
                    pool[(ray[2], ray[1])] = ray
                for fraction in (0.25, 0.45, 0.65, 0.85):
                    eligible = [r for r in repair_rays if r[0] >= fraction * remaining]
                    for ray in sorted(eligible, key=lambda r: (r[1], -r[0], r[2]))[:4]:
                        pool[(ray[2], ray[1])] = ray
                rays = []
                limit = budget if fallback is None else min(budget, fallback[0] - spent)
                for _, length, i, start, end, t0 in sorted(pool.values(), key=lambda r: (r[1], r[2])):
                    if length + 0.0151 > limit or not clearance(start, end, starts, ends):
                        continue
                    hits = net.pop.hits(start, end)
                    hits = hits[uncovered[hits]]
                    mass = float(weights[hits].sum())
                    if mass > 1e-12:
                        rays.append((length, mass, hits, (length, i, start, end, t0)))
                pairs = []
                for x, (lx, mx, hx, rx) in enumerate(rays):
                    for y in range(x + 1, len(rays)):
                        ly, my, hy, ry = rays[y]
                        cost = lx + ly
                        if cost > limit + 1e-12:
                            break
                        if rx[1] == ry[1] or mx + my < remaining - 1e-11:
                            continue
                        pairs.append((cost, x, y))
                for cost, x, y in sorted(pairs):
                    if fallback is not None and spent + cost >= fallback[0] - 1e-10:
                        break
                    _, mx, hx, rx = rays[x]
                    _, my, hy, ry = rays[y]
                    shared = np.intersect1d(hx, hy, assume_unique=True)
                    if mx + my - float(weights[shared].sum()) < remaining - 1e-11:
                        continue
                    if not clearance(ry[2], ry[3], rx[2][None, :], rx[3][None, :]):
                        continue
                    if nearest[rx[1]] == nearest[ry[1]]:
                        gap = math.dist(rx[2], ry[2])
                        if abs(rx[4] - ry[4]) >= EPS and gap < 0.0151:
                            continue
                    repair = completed_repair(rx, ry)
                    if repair.mass >= target - 1e-11:
                        fallback = (spent + cost, repair)
                        break
            if best is None or recovery_step == max_steps - 1:
                break
            if fallback is not None and spent + 0.0151 >= fallback[0] - 1e-10:
                break
            greedy_km = math.dist(best[2], best[3])
            greedy_hits = net.pop.hits(best[2], best[3])
            greedy_gain = float(residual[greedy_hits].sum())
            if greedy_gain <= 1e-12 or greedy_km > budget + 1e-12:
                break
            if greedy_gain >= remaining - 1e-11:
                cost = spent + greedy_km
                if fallback is None or cost < fallback[0] - 1e-10:
                    repair = completed_repair(best)
                    if repair.mass >= target - 1e-11:
                        fallback = (cost, repair)
                break
            if fallback is not None and spent + greedy_km + 0.0151 >= fallback[0]:
                break
            budget -= greedy_km
        if best is None:
            break
        _, i, start, end, t = best
        a, b, division = runs[nearest[i]]
        if t <= EPS:
            root = a
        elif t >= 1 - EPS:
            root = b
        else:
            root = next((u for s, u in division if abs(s - t) < EPS), None)
            if root is None:
                root = net.append(start)
                division.append((t, root))
        if bend is None:
            leaf = net.append(end)
            net.edit([], [(root, leaf)])
            register(root, leaf)
        else:
            middle = net.append(bend)
            leaf = net.append(end)
            net.edit([], [(root, middle), (middle, leaf)])
            register(root, middle)
            register(middle, leaf)
    if recovering and fallback is not None:
        repair = fallback[1]
        net.xy, net.adj, net.links = repair.xy, repair.adj, repair.links
        net.count, net.mass = repair.count, repair.mass
        return
    for a, b, division in runs:
        if division:
            chain = [a] + [u for _, u in sorted(division)] + [b]
            net.edit([edge(a, b)], zip(chain, chain[1:]))


def baseline_value(city, name):
    for c in (city, city.get('real'), city.get('baseline'), city.get('real_metrics')):
        if isinstance(c, dict):
            value = c.get('real_' + name, c.get(name) if c is not city else None)
            if isinstance(value, (int, float)) and math.isfinite(value):
                return float(value)
    return None


def build_network(people, peaks, city=None):
    city = {} if city is None else city
    p = np.clip(np.asarray(peaks, dtype=float).reshape(-1, 2), -30, 30)
    k = len(p)
    if k <= 1:
        return {'nodes': p.tolist(), 'links': [], 'peaks': list(range(k))}
    pop = Population(people)
    tau = 1350 + 0.000185 * pop.total
    hard = float(pop.w[pop.raw >= tau].sum())
    soft = float(pop.w @ np.clip((pop.raw / tau - 0.95) / 0.10, 0, 1))
    target = float(np.clip(max(hard - 0.001, soft) + 0.0315, 0.540, 0.768))
    real_near = baseline_value(city, 'people_near')
    real_d = baseline_value(city, 'mean_detour')
    real_b = baseline_value(city, 'cut_off_share')
    if real_near is not None and 0 <= real_near < 1:
        target = min(0.99999, real_near + 0.0207)
    target = min(target, float(pop.w.sum()))
    detour = 1.354 if real_d is None else min(1.354, max(1.000001, real_d - 0.0453))
    bridge = 0.020 if real_b is None else max(0, min(0.020, real_b - 0.0152))
    solver = Backbone(p, pop, detour, bridge, target)
    seeds = [start_tree(p, pop, 0.43), start_tree(p, pop, 0.92), start_ring(p)]
    weighted = []
    for strength, starts in ((0.36, 10), (0.60, 6)):
        xy, links = start_ring(p, pop, reward_scale=strength, starts=starts)
        if links == seeds[-1][1] or any(links == item[2] for item in weighted):
            continue
        ring = Network(pop, xy, links)
        d, b, length, *_ = solver.stats(xy, links)
        estimate = (length + 690 * max(0, target - ring.mass) + 95 * max(0, d - detour)
                    + 250 * max(0, b / max(length, EPS) - bridge))
        weighted.append((estimate, xy, links))
    if weighted:
        _, xy, links = min(weighted, key=lambda item: item[0])
        seeds.append((xy, links))
    sparse = start_sparse(p, solver)
    if sparse is not None and not any(sparse[1] == links for _, links in seeds):
        seeds.append(sparse)
    gabriel = start_gabriel(p, solver)
    if gabriel is not None and not any(
            gabriel[1] == links and np.array_equal(gabriel[0], xy)
            for xy, links in seeds):
        seeds.append(gabriel)
    alternatives = []
    for xy, links in seeds:
        net = solver.augment(Network(pop, xy, links))
        solver.prune(net, passes=2)
        d, b, length, *_ = solver.stats(net.xy, net.links)
        penalty = 4200 * max(0, d - detour) + 18000 * max(0, b / max(EPS, length) - bridge)
        alternatives.append((length + 690 * max(0, target - net.mass) + penalty, net))
    alternatives.sort(key=lambda item: item[0])
    best = None
    for index, (estimate, net) in enumerate(alternatives):
        if index >= 2 and best is not None and best[0][0] <= EPS and (index >= 3 or estimate > alternatives[0][0] + 22):
            break
        if solver.feasible(net.xy, net.links):
            solver.exchange(net, net.mass - 0.0015, 3)
            solver.relax(net, net.mass - 0.0015, 1)
            solver.bend_existing(net)
        cover(net, min(target + 0.00035, float(pop.w.sum())))
        xy, links = planarize(net.xy, net.links, k)
        net = Network(pop, xy, links)
        if net.mass < target - 1e-10:
            cover(net, target)
            xy, links = planarize(net.xy, net.links, k)
            net = Network(pop, xy, links)
        if not solver.feasible(net.xy, net.links):
            net = solver.augment(net, steps=20)
        if solver.feasible(net.xy, net.links):
            floor = min(net.mass, target)
            solver.prune(net, floor)
            solver.exchange(net, floor, 12 if index == 0 else 8)
            solver.polish_geometry(net, floor, 1, spur_only=True)
            solver.relax(net, floor, 3)
            solver.prune(net, floor)
        xy, links = planarize(net.xy, net.links, k)
        cleaned = Network(pop, xy, links)
        for candidate in (cleaned, net):
            d, b, length, *_ = solver.stats(candidate.xy, candidate.links)
            violation = (max(0, target - candidate.mass - 1e-10)
                         + max(0, d - detour - 1e-10)
                         + max(0, b / max(length, EPS) - bridge - 1e-10))
            score = (violation, length)
            if best is None or score < best[0]:
                best = score, candidate
    net = best[1]
    if best[0][0] <= EPS and solver.feasible(net.xy, net.links):
        polished = Network(pop, list(net.xy), sorted(net.links))
        floor = min(polished.mass, target)
        solver.prune(polished, floor, passes=2)
        solver.relax(polished, floor, 7, polish=True)
        solver.prune(polished, floor, passes=3)
        solver.relax(polished, floor, 3, polish=True)
        solver.prune(polished, floor, passes=2)
        rebuilt = Network(pop, list(polished.xy), sorted(polished.links))
        if (np.array_equal(rebuilt.count, polished.count)
                and abs(rebuilt.mass - polished.mass) <= 1e-9):
            xy, links = planarize(rebuilt.xy, rebuilt.links, k)
            for candidate in (Network(pop, xy, links), rebuilt):
                rounded = [np.array([round(float(x), 9) for x in point]) for point in candidate.xy]
                checked = Network(pop, rounded, sorted(candidate.links))
                d, b, length, *_ = solver.stats(checked.xy, checked.links)
                violation = (max(0, target - checked.mass - 1e-10)
                             + max(0, d - detour - 1e-10)
                             + max(0, b / max(length, EPS) - bridge - 1e-10))
                if (checked.mass >= floor - 1e-11 and d <= detour + EPS
                        and b <= bridge * length + EPS and (violation, length) < best[0]):
                    best = (violation, length), checked
                    net = checked
    if best[0][0] <= EPS and net.mass >= target - 1e-11:
        original = net
        net = solver.drop_and_recover(net, target, max_trials=14)
        recovered = net is not original
        trial = Network(pop, list(net.xy), sorted(net.links))
        merged = solver.merge_spurs(trial, target)
        if recovered or merged > 0.0005:
            solver.polish_geometry(trial, target, 2)
            solver.prune(trial, target, passes=2)
            baseline_km = sum(math.dist(net.xy[a], net.xy[b]) for a, b in sorted(net.links))
            xy, links = planarize(trial.xy, trial.links, k)
            rounded = [np.array([round(float(x), 9) for x in point]) for point in xy]
            checked = Network(pop, rounded, links)
            d, cut, km, *_ = solver.stats(checked.xy, checked.links, cap=detour + EPS)
            if (km < baseline_km - 0.0005 and checked.mass >= target - 1e-11
                    and d <= detour + EPS and cut <= bridge * km + EPS):
                net = checked
    used = sorted(set(range(k)) | {u for e in net.links for u in e})
    indices = {u: i for i, u in enumerate(used)}
    return {
        'nodes': [[round(float(x), 9) for x in net.xy[u]] for u in used],
        'links': [[indices[a], indices[b]] for a, b in sorted(net.links)],
        'peaks': list(range(k)),
    }


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as source:
        city = json.load(source)
    result = build_network(city['people'], city['peaks'], city)
    with open(sys.argv[2], 'w', encoding='utf-8') as destination:
        json.dump(result, destination, allow_nan=False, separators=(',', ':'))

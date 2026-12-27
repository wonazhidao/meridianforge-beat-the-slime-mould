"""Deterministic Euclidean railway design with population-aware Steiner trees."""

import json
import math
import sys
from itertools import combinations

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


RADIUS = 0.999
EPS = 1e-8


def edge(u, v):
    return (u, v) if u < v else (v, u)


def norm(x):
    return np.hypot(x[..., 0], x[..., 1])


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def top(values, n):
    if len(values) <= n:
        ids = np.arange(len(values))
    else:
        ids = np.argpartition(-values, n - 1)[:n]
    return ids[np.lexsort((ids, -values[ids]))]


class Population:
    def __init__(self, people):
        rows = np.asarray(people, dtype=float).reshape(-1, 3)
        weights = rows[:, 2]
        self.total = float(weights.sum())
        valid = (weights > 0) & (norm(rows[:, :2] - np.clip(rows[:, :2], -30, 30)) <= 1.0)
        self.xy = rows[valid, :2]
        self.raw = weights[valid]
        self.w = self.raw / max(self.total, 1.0)
        self.tree = cKDTree(self.xy)

    def hits(self, a, b):
        v = b - a
        length = float(norm(v))
        pieces = max(1, math.ceil(length / 1.0))
        samples = a + np.linspace(0.0, 1.0, pieces + 1)[:, None] * v
        radius = math.hypot(RADIUS, length / (2 * pieces)) + EPS
        neighborhoods = self.tree.query_ball_point(samples, radius)
        hits = set().union(*neighborhoods)
        ids = np.asarray(sorted(hits), dtype=np.intp)
        if not len(ids):
            return ids
        delta = self.xy[ids] - a
        t = np.clip((delta @ v) / max(float(v @ v), 1e-24), 0, 1)
        residual = delta - t[:, None] * v
        return ids[np.sum(residual * residual, axis=1) <= RADIUS ** 2 + 1e-12]

    def centers(self):
        xy, w = self.xy, self.w
        if len(xy) < 2:
            return np.clip(xy, -30, 30), csr_matrix((len(xy), len(xy)))
        seeds = xy[top(w, min(len(xy), 4500))]
        ds, ids = self.tree.query(seeds, k=min(9, len(xy)))
        source, neighbor = np.nonzero((ds > EPS) & (ds < 2 * RADIUS - 0.002))
        a, b = seeds[source], xy[ids[source, neighbor]]
        middle = (a + b) * 0.5
        probes = np.unique(np.round(np.vstack((seeds, middle)), 6), axis=0)
        d, support = self.tree.query(probes, k=min(4, len(xy)))
        inside = d <= RADIUS - 0.0005
        support_w = w[support] * inside
        den = np.maximum(support_w.sum(axis=1), 1e-30)
        centroid = np.sum(xy[support] * support_w[..., None], axis=1) / den[:, None]
        direction = centroid - probes
        v2 = np.sum(direction * direction, axis=1)
        delta = probes[:, None, :] - xy[support]
        linear = np.sum(delta * direction[:, None, :], axis=2)
        slack = (RADIUS - 0.0002) ** 2 - d * d
        roots = (-linear + np.sqrt(np.maximum(0, linear * linear + v2[:, None] * slack)))
        roots /= np.maximum(v2[:, None], 1e-30)
        bounds = np.where(inside & (v2[:, None] > 1e-16), roots, 1.0)
        centroid = probes + np.clip(bounds.min(axis=1), 0, 1)[:, None] * direction
        centers = np.unique(np.round(np.clip(np.vstack((xy, probes, centroid)), -30, 30), 6), axis=0)
        lists = self.tree.query_ball_point(centers, RADIUS)
        counts = np.fromiter(map(len, lists), dtype=np.intp, count=len(centers))
        indptr = np.r_[0, np.cumsum(counts)]
        indices = np.fromiter((i for row in lists for i in row), dtype=np.intp, count=int(indptr[-1]))
        matrix = csr_matrix((np.ones(len(indices)), indices, indptr), shape=(len(centers), len(xy)))
        return centers, matrix


class Network:
    def __init__(self, pop, nodes, links):
        self.pop = pop
        self.xy = [np.asarray(p, dtype=float).copy() for p in nodes]
        self.adj = [set() for _ in self.xy]
        self.links = {}
        self.count = np.zeros(len(pop.w), dtype=np.int32)
        self.mass = 0.0
        self.change([], links)

    def append(self, p):
        i = len(self.xy)
        self.xy.append(np.asarray(p, dtype=float).copy())
        self.adj.append(set())
        return i

    def pop_unused(self):
        self.xy.pop()
        self.adj.pop()

    def change(self, remove, add, floor=-1.0, move=None):
        remove = sorted(set(remove))
        removed = set(remove)
        add = sorted({edge(a, b) for a, b in add if a != b} - (self.links.keys() - removed)) if len(add) else []
        old = [(e, self.links[e]) for e in remove]
        coords = self.xy
        if move is not None:
            u, point = move
            previous = coords[u]
            coords[u] = point
        new = [(e, self.pop.hits(coords[e[0]], coords[e[1]])) for e in add]
        count, weight = self.count, self.pop.w
        mass = self.mass
        for _, hits in old:
            count[hits] -= 1
            mass -= float(weight[hits[count[hits] == 0]].sum())
        for _, hits in new:
            mass += float(weight[hits[count[hits] == 0]].sum())
            count[hits] += 1
        if mass + 1e-11 < floor:
            for _, hits in new:
                count[hits] -= 1
            for _, hits in old:
                count[hits] += 1
            if move is not None:
                coords[u] = previous
            return False
        self.mass = mass
        for (a, b), _ in old:
            del self.links[a, b]
            self.adj[a].remove(b)
            self.adj[b].remove(a)
        for (a, b), hits in new:
            self.links[a, b] = hits
            self.adj[a].add(b)
            self.adj[b].add(a)
        return True


def planarize(nodes, links):
    xy = list(nodes)
    edges = np.asarray(sorted(set(links)), dtype=np.intp).reshape(-1, 2)
    if not len(edges):
        return xy, []
    p = np.asarray(xy)
    starts = p[edges[:, 0]]
    ends = p[edges[:, 1]]
    vectors = ends - starts
    low, high = np.minimum(starts, ends), np.maximum(starts, ends)
    keys = {tuple(np.round(q, 8)): i for i, q in reversed(list(enumerate(p)))}
    splits = [[] for _ in edges]
    for i, (a, b) in enumerate(edges):
        if float(norm(vectors[i])) < EPS:
            continue
        js = np.flatnonzero(np.all((low[i] <= high[i + 1:] + EPS) & (high[i] + EPS >= low[i + 1:]), axis=1)) + i + 1
        if not len(js):
            continue
        delta = starts[js] - starts[i]
        den = cross(vectors[i], vectors[js])
        proper = np.abs(den) > 1e-10
        jd = js[proper]
        t = cross(delta[proper], vectors[jd]) / den[proper]
        s = cross(delta[proper], vectors[i]) / den[proper]
        valid = (t >= -EPS) & (t <= 1 + EPS) & (s >= -EPS) & (s <= 1 + EPS)
        for j, u, v in zip(jd[valid], t[valid], s[valid]):
            inner_u, inner_v = EPS < u < 1 - EPS, EPS < v < 1 - EPS
            if not (inner_u or inner_v):
                continue
            if not inner_u:
                k = int(a if u < 0.5 else b)
            elif not inner_v:
                k = int(edges[j, 0 if v < 0.5 else 1])
            else:
                pos = np.clip(starts[i] + u * vectors[i], -30, 30)
                key = tuple(np.round(pos, 8))
                k = keys.get(key)
                if k is None:
                    k = len(xy)
                    keys[key] = k
                    xy.append(pos)
            if inner_u:
                splits[i].append((float(u), k))
            if inner_v:
                splits[j].append((float(v), k))
        collinear = js[~proper & (np.abs(cross(delta, vectors[i])) < 1e-9)]
        for j in collinear:
            for x, y in ((i, j), (j, i)):
                vec = vectors[x]
                vv = float(vec @ vec)
                if vv < 1e-16:
                    continue
                for k in edges[y]:
                    t0 = float((p[k] - starts[x]) @ vec) / vv
                    if EPS < t0 < 1 - EPS:
                        splits[x].append((t0, int(k)))
    links_out = set()
    for (a, b), division in zip(edges, splits):
        route = [int(a)]
        last = -1.0
        for t, k in sorted(division):
            if t - last > EPS:
                route.append(k)
                last = t
        route.append(int(b))
        links_out.update(edge(u, v) for u, v in zip(route, route[1:]) if u != v)
    return xy, sorted(links_out)


def median(points, start=None, steps=33):
    q = points.mean(axis=0) if start is None else start.copy()
    for _ in range(steps):
        weights = 1.0 / np.maximum(norm(points - q), 1e-7)
        q = (weights @ points) / weights.sum()
    return np.clip(q, -30, 30)


def fermat(p):
    for i in range(3):
        a, b = p[(i + 1) % 3] - p[i], p[(i + 2) % 3] - p[i]
        if float(a @ b) <= -0.5 * float(norm(a) * norm(b)):
            return p[i].copy()
    a, b, c = p
    rotation = np.array([[0.5, -math.sqrt(3) / 2], [math.sqrt(3) / 2, 0.5]])
    if cross(b - a, c - a) > 0:
        rotation = rotation.T
    x = a + rotation @ (b - a)
    y = b + rotation @ (c - b)
    v, w = x - c, y - a
    den = float(cross(v, w))
    if abs(den) < 1e-12:
        return median(p)
    return np.clip(c + (float(cross(a - c, w)) / den) * v, -30, 30)


def steiner_options(xy, adj, eligible=None):
    options = []
    for u, neighbors in enumerate(adj):
        if len(neighbors) < 2:
            continue
        seq = sorted(neighbors if eligible is None else neighbors & eligible)
        for a, b in combinations(seq, 2):
            pa, pb = xy[a] - xy[u], xy[b] - xy[u]
            la, lb = float(norm(pa)), float(norm(pb))
            if min(la, lb) < 0.085 or float(pa @ pb) <= -0.495 * la * lb:
                continue
            points = np.asarray([xy[u], xy[a], xy[b]])
            s = fermat(points)
            lengths = norm(points - s)
            save = la + lb - float(lengths.sum())
            if save > 0.022 and lengths.min() > 0.035:
                options.append((save, u, a, b, s))
    options.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    return options


def start_tree(p, pop, discount):
    k = len(p)
    distance = cdist(p, p)
    weight = np.maximum(distance, 1e-12)
    near = np.argsort(distance, axis=1, kind='stable')[:, :min(13, k)]
    local = sorted({edge(i, int(j)) for i in range(k) for j in near[i] if i != j})
    for a, b in local:
        length = float(distance[a, b])
        density = float(pop.w[pop.hits(p[a], p[b])].sum()) / (length + 0.75)
        weight[a, b] = weight[b, a] = max(length, 1e-12) / (1 + discount * min(1.6, density * 230))
    if k == 1:
        return list(p), []
    np.fill_diagonal(weight, 0)
    tree = minimum_spanning_tree(csr_matrix(weight)).tocoo()
    xy = list(p)
    adj = [set() for _ in xy]
    for a, b in zip(tree.row, tree.col):
        adj[a].add(int(b))
        adj[b].add(int(a))
    for step in range(31):
        opts = steiner_options(xy, adj)
        if not opts or opts[0][0] < 0.055:
            break
        _, u, a, b, s = opts[0]
        r = len(xy)
        xy.append(s)
        adj.append({u, a, b})
        for v in (a, b):
            adj[u].remove(v)
            adj[v].remove(u)
        for v in (u, a, b):
            adj[v].add(r)
        if step % 4 == 3:
            for v in range(k, len(xy)):
                xy[v] = median(np.asarray([xy[j] for j in sorted(adj[v])]), xy[v], 14)
    return planarize(xy, [(u, v) for u, ns in enumerate(adj) for v in ns if u < v])


class Backbone:
    def __init__(self, peaks, pop, detour, bridge):
        self.k = len(peaks)
        self.i, self.j = np.triu_indices(self.k, 1)
        distance = norm(peaks[self.i] - peaks[self.j])
        distinct = distance > 1e-7
        self.i, self.j = self.i[distinct], self.j[distinct]
        self.euclid = distance[distinct]
        self.pop = pop
        self.detour = detour
        self.bridge = bridge

    def stats(self, xy, links, all_distances=False, cuts=False):
        xy = np.asarray(xy)
        es = np.asarray(sorted(links), dtype=np.intp).reshape(-1, 2)
        a, b = es.T
        lengths = norm(xy[a] - xy[b])
        n = len(xy)
        mat = csr_matrix((np.r_[lengths, lengths], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
        d = dijkstra(mat, directed=False, indices=None if all_distances else np.arange(self.k))
        ratios = d[self.i, self.j] / self.euclid
        md = float(ratios.mean()) if len(ratios) else 1.0
        graph = nx.Graph()
        graph.add_nodes_from(range(self.k))
        graph.add_edges_from(map(tuple, es.tolist()))
        bridges = sorted(edge(u, v) for u, v in nx.bridges(graph))
        all_peaks = set(range(self.k))
        total_bridge = 0.0
        path_bridge = np.zeros((n, n)) if cuts else None
        for u, v in bridges:
            graph.remove_edge(u, v)
            left = nx.node_connected_component(graph, u)
            if 0 < len(all_peaks & left) < self.k:
                length = float(norm(xy[u] - xy[v]))
                total_bridge += length
                if cuts:
                    ids = sorted(left)
                    right = sorted(graph.nodes - left)
                    path_bridge[np.ix_(ids, right)] += length
                    path_bridge[np.ix_(right, ids)] += length
            graph.add_edge(u, v)
        return md, total_bridge, float(lengths.sum()), d, path_bridge, set(bridges)

    @staticmethod
    def clearance(a, b, starts, ends):
        v = b - a
        length = float(norm(v))
        if length <= 0.045:
            return False
        unit = v / length
        d = ends - starts
        size = norm(d)
        projection = d @ unit
        parallel = (np.abs(projection) >= 0.966 * size) & (size > 0.12)
        if not parallel.any():
            return True
        p = (starts[parallel] - a) @ unit
        q = p + projection[parallel]
        lo = np.maximum(0, np.minimum(p, q))
        hi = np.minimum(length, np.maximum(p, q))
        overlap = hi - lo
        lane = cross(unit, starts[parallel] - a)
        slope = cross(unit, d[parallel]) / projection[parallel]
        h1, h2 = lane + slope * (lo - p), lane + slope * (hi - p)
        close = np.maximum(np.abs(h1), np.abs(h2)) < 0.16
        threshold = np.minimum(0.43, 0.72 * np.minimum(length, size[parallel]))
        return not bool(np.any(close & (overlap > threshold)))

    def augment(self, net):
        for _ in range(72):
            md, br, length, dist, cut, _ = self.stats(net.xy, net.links, True, True)
            need_d = max(0.0, md - self.detour)
            need_b = max(0.0, br - self.bridge * length)
            if need_d <= 1e-7 and need_b <= 1e-7:
                break
            es = np.asarray(sorted(net.links), dtype=np.intp).reshape(-1, 2)
            p = np.asarray(net.xy)
            active = np.unique(es)
            if len(active) < 2:
                break
            starts, ends = p[es[:, 0]], p[es[:, 1]]
            vectors = ends - starts
            sizes = norm(vectors)
            offset = p[active, None, :] - starts[None, :, :]
            t = np.sum(offset * vectors[None, :, :], axis=2) / np.maximum(sizes * sizes, 1e-20)
            nu, ne = np.nonzero((t > 0.025) & (t < 0.975) & (sizes[None, :] > 0.15))
            aa, bb = np.triu_indices(len(active), 1)
            u = np.r_[active[aa], active[nu]]
            v = np.r_[active[bb], es[ne, 0]]
            w = np.r_[active[bb], es[ne, 1]]
            alpha = np.r_[np.zeros(len(aa)), t[nu, ne]]
            feet = p[v] + alpha[:, None] * (p[w] - p[v])
            km = norm(feet - p[u])
            host = norm(p[w] - p[v])
            route = np.minimum(dist[u, v] + alpha * host, dist[u, w] + (1 - alpha) * host)
            saved = (1 - alpha) * cut[u, v] + alpha * cut[u, w]
            viable = (km > 0.045) & ((route - km > 0.10) | (saved > 0.02))
            for idx in np.flatnonzero(viable & (v == w)):
                if edge(int(u[idx]), int(v[idx])) in net.links:
                    viable[idx] = False
            ids = np.flatnonzero(viable)
            if not len(ids):
                break
            scale = (km[ids] + 0.75) ** 0.90
            gap = np.maximum(0, route[ids] - km[ids])
            screen_detour = np.minimum(gap, 21.0) * np.sqrt(np.minimum(gap / (km[ids] + 0.8), 6.0)) / scale
            screen_bridge = np.minimum(saved[ids], need_b + 8.0) / scale
            shortlist = set(ids[top(screen_detour, 120 if need_d else 35)])
            shortlist.update(ids[top(screen_bridge, 105 if need_b else 12)])
            direct = ids[(v[ids] == w[ids]) & (u[ids] < self.k) & (v[ids] < self.k)]
            if len(direct):
                shortlist.update(direct[top((route[direct] - km[direct]) / (km[direct] + 1), 35)])
            old = dist[self.i, self.j]
            base = dist[:self.k]
            ranked = []
            shortlist = np.asarray(sorted(shortlist), dtype=np.intp)
            for begin in range(0, len(shortlist), 64):
                ids = shortlist[begin:begin + 64]
                left = base[:, u[ids]].T
                right = np.minimum(base[:, v[ids]].T + (alpha[ids] * host[ids])[:, None],
                                   base[:, w[ids]].T + ((1 - alpha[ids]) * host[ids])[:, None])
                via = np.minimum(left[:, self.i] + right[:, self.j], left[:, self.j] + right[:, self.i])
                gain = np.maximum(0, old - via - km[ids, None]) / self.euclid
                gain = gain.sum(axis=1) / max(1, len(old))
                gd = (np.minimum(gain, need_d + 0.008) / max(0.038, need_d)) if need_d else 0.09 * gain
                gb = (np.minimum(saved[ids], need_b + 1.0) / max(5.0, need_b)) if need_b else 0.0
                score = (gd + gb) / (km[ids] + 0.80) ** 0.9
                ranked.extend((float(s), int(i)) for s, i in zip(score, ids) if s > 1e-9)
            ranked.sort(key=lambda pair: (-pair[0], pair[1]))
            best = None
            base_score = -1.0
            valid_count = 0
            for score, idx in ranked:
                a = int(u[idx])
                b = int(v[idx])
                c = int(w[idx])
                foot = feet[idx]
                if not self.clearance(p[a], foot, starts, ends):
                    continue
                hits = self.pop.hits(p[a], foot)
                gain = float(self.pop.w[hits[net.count[hits] == 0]].sum())
                score *= 1 + min(0.55, 75 * gain / (km[idx] + 1.0))
                valid_count += 1
                if score > base_score:
                    base_score, best = score, (a, b, c, foot)
                if valid_count >= 25:
                    break
            if best is None:
                break
            a, b, c, foot = best
            links = set(net.links)
            xy = list(net.xy)
            if b != c:
                r = len(xy)
                xy.append(foot)
                links.remove(edge(b, c))
                links.update((edge(b, r), edge(c, r), edge(a, r)))
            else:
                links.add(edge(a, b))
            xy, links = planarize(xy, links)
            net = Network(self.pop, xy, links)
        return net

    def prune(self, net, floor=None):
        d0, b0, l0, _, _, bridges = self.stats(net.xy, net.links)
        dmax = max(d0 + 1e-9, self.detour + 0.008)
        bmax = max(b0 / max(l0, EPS) + 1e-9, self.bridge + 0.0009)
        candidates = sorted(net.links, key=lambda e: (-float(norm(net.xy[e[0]] - net.xy[e[1]])), e))
        for e in candidates:
            if e in bridges or e not in net.links:
                continue
            ids = net.links[e]
            loss = float(self.pop.w[ids[net.count[ids] == 1]].sum())
            a, b = e
            km = float(norm(net.xy[a] - net.xy[b]))
            if floor is None and 515 * loss > km + 0.12:
                continue
            if floor is not None and net.mass - loss + 1e-11 < floor:
                continue
            d, br, length, _, _, new_bridges = self.stats(net.xy, net.links.keys() - {e})
            if d <= dmax and br <= bmax * max(length, EPS):
                net.change([e], [], -1.0 if floor is None else floor)
                bridges = new_bridges
        return net


def cover(net, target, core):
    if net.mass >= target or not net.links or not len(net.pop.xy):
        return
    population = net.pop
    centers, disks = population.centers()
    if not len(centers):
        return
    if len(population.xy) == 1:
        disks = csr_matrix(np.ones((len(centers), 1)))
    best_sq = np.full(len(centers), np.inf)
    nearest = np.zeros(len(centers), dtype=np.intp)
    params = np.zeros(len(centers))
    runs = []

    def register(a, b, fixed):
        idx = len(runs)
        runs.append((a, b, [], fixed))
        p, q = net.xy[a], net.xy[b]
        direction = q - p
        delta = centers - p
        t = np.clip(np.sum(delta * direction, axis=1) / max(float(direction @ direction), 1e-20), 0, 1)
        from_foot = delta - t[:, None] * direction
        sq = np.sum(from_foot * from_foot, axis=1)
        better = sq < best_sq - 1e-12
        best_sq[better], nearest[better], params[better] = sq[better], idx, t[better]

    for a, b in sorted(net.links):
        register(a, b, True)
    for _ in range(560):
        remaining = target - net.mass
        if remaining <= 1e-10:
            break
        uncovered = net.count == 0
        gain = disks @ (population.w * uncovered)
        distance = np.sqrt(best_sq)
        good = (gain > 1e-12) & (distance > 1e-5)
        ids = np.flatnonzero(good)
        if not len(ids):
            break
        choices = []
        for offset, power in ((0.58, 0.89), (0.22, 1.0), (1.55, 0.72)):
            ranked = ids[top(gain[ids] / (distance[ids] + offset) ** power, 115)]
            occupied = set()
            for i in ranked:
                cell = tuple(np.floor(centers[i] / 0.70).astype(int))
                if cell in occupied:
                    continue
                occupied.add(cell)
                choices.append(int(i))
                if len(occupied) >= 13:
                    break
        best = None
        best_score = -1.0
        for i in dict.fromkeys(choices):
            a, b, _, _ = runs[nearest[i]]
            start = net.xy[a] + params[i] * (net.xy[b] - net.xy[a])
            direction = (centers[i] - start) / distance[i]
            hits = population.hits(start, centers[i])
            hits = hits[uncovered[hits]]
            if not len(hits):
                continue
            delta = population.xy[hits] - start
            projection = delta @ direction
            height = cross(direction, delta)
            arrival = np.maximum(0, projection - np.sqrt(np.maximum(0, RADIUS ** 2 - height * height)))
            ordering = np.argsort(arrival, kind='stable')
            path = np.minimum(distance[i], arrival[ordering] + 0.00018)
            mass = np.cumsum(population.w[hits[ordering]])
            score = (np.minimum(mass, remaining) + 0.06 * np.maximum(0, mass - remaining)) / (path + 0.40) ** 0.94
            score[path < 1e-5] = -1
            j = int(np.argmax(score))
            if score[j] > best_score:
                best_score = float(score[j])
                best = (i, start, np.clip(start + path[j] * direction, -30, 30))
        if best is None:
            break
        i, start, end = best
        a, b, division, fixed = runs[nearest[i]]
        t = float(params[i])
        if t <= EPS:
            root = a
        elif t >= 1 - EPS:
            root = b
        else:
            root = next((idx for s, idx in division if abs(s - t) < EPS), None)
            if root is None:
                root = net.append(start)
                division.append((t, root))
                if fixed:
                    core.add(root)
        leaf = net.append(end)
        net.change([], [edge(root, leaf)])
        register(root, leaf, False)
    for a, b, division, _ in runs:
        if division:
            chain = [a] + [u for _, u in sorted(division)] + [b]
            net.change([edge(a, b)], list(zip(chain, chain[1:])))


def polish_spurs(net, core, target):
    floor = min(target, net.mass)
    for sweep in range(6):
        start_length = sum(float(norm(net.xy[a] - net.xy[b])) for a, b in net.links)
        movable = set(range(len(net.xy))) - core
        for _ in range(5 if sweep < 3 else 2):
            accepted = False
            for _, u, a, b, point in steiner_options(net.xy, net.adj, movable)[:24]:
                r = net.append(point)
                if net.change([edge(u, a), edge(u, b)], [(u, r), (a, r), (b, r)], floor):
                    movable.add(r)
                    accepted = True
                    break
                net.pop_unused()
            if not accepted:
                break
        order = sorted(movable, key=lambda u: (-len(net.adj[u]), u))
        if sweep % 2:
            order.reverse()
        for u in order:
            neighbors = sorted(net.adj[u])
            if not neighbors:
                continue
            remove = [edge(u, v) for v in neighbors]
            here = net.xy[u]
            pts = np.asarray([net.xy[v] for v in neighbors])
            if len(neighbors) <= 2:
                add = [edge(*neighbors)] if len(neighbors) == 2 else []
                if net.change(remove, add, floor):
                    continue
            if len(neighbors) == 1:
                low, high = 0.0, 1.0
                for _ in range(10):
                    mid = (low + high) / 2
                    point = pts[0] + mid * (here - pts[0])
                    if net.change(remove, remove, floor, (u, point)):
                        high = mid
                    else:
                        low = mid
                continue
            goal = median(pts, here)
            current = float(norm(pts - here).sum())
            if current - float(norm(pts - goal).sum()) < 0.009:
                continue
            lower, upper = 0.0, 1.0
            for step in range(8):
                fraction = 1.0 if step == 0 else (lower + upper) / 2
                point = here + fraction * (goal - here)
                distances = norm(pts - point)
                saves = current - float(distances.sum())
                if distances.min() < 0.004 or saves < 0.004:
                    if distances.min() < 0.004:
                        upper = fraction
                    else:
                        lower = fraction
                    continue
                if net.change(remove, remove, floor, (u, point)):
                    lower = fraction
                    if step == 0:
                        break
                else:
                    upper = fraction
        end_length = sum(float(norm(net.xy[a] - net.xy[b])) for a, b in net.links)
        if start_length - end_length < 0.015:
            break


def baseline_value(city, name):
    for container in (city, city.get('real'), city.get('baseline'), city.get('real_metrics')):
        if not isinstance(container, dict):
            continue
        keys = ('real_' + name,) if container is city else (name, 'real_' + name)
        for key in keys:
            value = container.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                return float(value)
    return None




def tsp_ring(p):
    k = len(p)
    if k <= 2:
        return list(p), [(0, 1)] if k == 2 else []
    D = cdist(p, p)
    best_tour, best_len = None, 1e18
    for start in range(min(k, 16)):
        unv = set(range(k))
        tour = [start]
        unv.remove(start)
        while unv:
            u = tour[-1]
            nxt = min(unv, key=lambda v: (D[u, v], v))
            tour.append(nxt)
            unv.remove(nxt)
        improved = True
        iters = 0
        while improved and iters < 200:
            improved = False
            iters += 1
            for i in range(k):
                a, b = tour[i], tour[(i + 1) % k]
                for j in range(i + 2, k):
                    if i == 0 and j == k - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % k]
                    if D[a, c] + D[b, d] + 1e-9 < D[a, b] + D[c, d]:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
        L = float(sum(D[tour[i], tour[(i + 1) % k]] for i in range(k)))
        if L < best_len:
            best_len, best_tour = L, tour
    edges = [edge(best_tour[i], best_tour[(i + 1) % k]) for i in range(k)]
    return planarize(list(p), edges)


def optimize_backbone_geometry(net, backbone, k, dmax, bmax, rounds=4):
    """Post-augment Steiner contraction + continuous non-peak relocation on the backbone."""
    for rnd in range(rounds):
        improved_any = False
        # 1) Fermat-Steiner 120-deg junctions on acute backbone corners
        for _ in range(12):
            opts = steiner_options(net.xy, net.adj)
            accepted = False
            for save, u, a, b, s in opts[:24]:
                if save < 0.04:
                    break
                r = net.append(s)
                cand_links = (set(net.links) - {edge(u, a), edge(u, b)}) | {edge(u, r), edge(a, r), edge(b, r)}
                d, br, length, _, _, _ = backbone.stats(net.xy, cand_links)
                if d <= dmax and br <= bmax * max(length, EPS):
                    if net.change([edge(u, a), edge(u, b)], [(u, r), (a, r), (b, r)]):
                        accepted = True
                        improved_any = True
                        break
                net.pop_unused()
            if not accepted:
                break

        # 2) Contract degree-2 non-peak vertices if direct edge shortens and preserves detour/bridge
        for u in list(range(k, len(net.xy))):
            nbs = sorted(net.adj[u])
            if len(nbs) != 2:
                continue
            a, b = nbs
            old_len = float(norm(net.xy[a] - net.xy[u]) + norm(net.xy[b] - net.xy[u]))
            new_len = float(norm(net.xy[a] - net.xy[b]))
            if old_len - new_len < 0.015:
                continue
            cand_links = (set(net.links) - {edge(u, a), edge(u, b)}) | {edge(a, b)}
            d, br, length, _, _, _ = backbone.stats(net.xy, cand_links)
            if d <= dmax and br <= bmax * max(length, EPS):
                if net.change([edge(u, a), edge(u, b)], [edge(a, b)]):
                    improved_any = True

        # 3) Continuous Weiszfeld coordinate pull on non-peak vertices (deg >= 3)
        non_peaks = [u for u in range(k, len(net.xy)) if len(net.adj[u]) >= 3]
        for u in non_peaks:
            nbs = sorted(net.adj[u])
            pts = np.asarray([net.xy[v] for v in nbs])
            here = net.xy[u]
            goal = median(pts, here, 20)
            cur_l = float(norm(pts - here).sum())
            goal_l = float(norm(pts - goal).sum())
            if cur_l - goal_l < 0.025:
                continue
            remove = [edge(u, v) for v in nbs]
            for frac in (1.0, 0.65, 0.35):
                cand_pt = np.clip(here + frac * (goal - here), -30.0, 30.0)
                if float(norm(pts - cand_pt).min()) < 0.02:
                    continue
                old_xy = net.xy[u]
                net.xy[u] = cand_pt
                d, br, length, _, _, _ = backbone.stats(net.xy, net.links)
                net.xy[u] = old_xy
                if d <= dmax and br <= bmax * max(length, EPS):
                    if net.change(remove, remove, -1.0, (u, cand_pt)):
                        improved_any = True
                        break
        if not improved_any:
            break
    return net


def bend_backbone_for_coverage(net, backbone, target, dmax, bmax, core):
    """Slightly curve long backbone edges into dense uncovered corridors before growing spurs.
    Yields massive population/km efficiency compared to dead-end spurs while staying strictly within detour/bridge limits.
    """
    pop = net.pop
    if net.mass >= target:
        return
    for _ in range(32):
        rem = target - net.mass
        if rem <= 1e-6:
            break
        uncov = net.count == 0
        best = None
        # Evaluate top candidate edges
        edges_sorted = sorted(
            net.links.keys(),
            key=lambda e: -float(norm(net.xy[e[0]] - net.xy[e[1]])),
        )
        for a, b in edges_sorted[:45]:
            pa, pb = net.xy[a], net.xy[b]
            v = pb - pa
            L = float(norm(v))
            if L < 2.2:
                continue
            unit = v / L
            perp = np.array([-unit[1], unit[0]])
            # Probe lateral offsets around mid-span
            local_best = None
            for t in (0.35, 0.50, 0.65):
                base_pt = pa + t * v
                for sign in (-1.0, 1.0):
                    for off in (0.7, 1.3, 2.0):
                        if off > 0.38 * L:
                            continue
                        pt = np.clip(base_pt + sign * off * perp, -30.0, 30.0)
                        d_km = float(norm(pt - pa) + norm(pb - pt) - L)
                        if d_km < 0.02:
                            continue
                        h1 = pop.hits(pa, pt)
                        h2 = pop.hits(pt, pb)
                        hits_new = np.union1d(h1, h2)
                        # Check mass net change: newly covered minus uniquely lost on (a,b)
                        old_hits = net.links[(a, b)]
                        lost_mask = (net.count[old_hits] == 1) & (~np.isin(old_hits, hits_new))
                        lost_m = float(pop.w[old_hits[lost_mask]].sum()) if lost_mask.any() else 0.0
                        gain_m = float(pop.w[hits_new[uncov[hits_new]]].sum()) if len(hits_new) else 0.0
                        net_gain = gain_m - lost_m
                        if net_gain <= 0.0005:
                            continue
                        eff = min(net_gain, rem) / (d_km + 0.08)
                        # Only accept bends with very strong efficiency (beats spurs easily!)
                        if eff > 0.0028 and (local_best is None or eff > local_best[0]):
                            local_best = (eff, d_km, net_gain, a, b, pt)
            if local_best is not None and (best is None or local_best[0] > best[0]):
                best = local_best
        if best is None:
            break
        eff, d_km, net_gain, a, b, pt = best
        # Verify detour & bridge bounds before committing
        r = net.append(pt)
        cand_links = (set(net.links) - {edge(a, b)}) | {edge(a, r), edge(r, b)}
        d, br, length, _, _, _ = backbone.stats(net.xy, cand_links)
        if d <= dmax and br <= bmax * max(length, EPS):
            if net.change([edge(a, b)], [edge(a, r), edge(r, b)]):
                core.add(r)
                continue
        net.pop_unused()
        # Prevent infinite loop if best candidate fails detour check: break if no valid bend found
        # Try next best by doing a quick single-pass fallback
        accepted = False
        for a2, b2 in edges_sorted[:30]:
            if (a2, b2) == (a, b):
                continue
            pa, pb = net.xy[a2], net.xy[b2]
            v = pb - pa
            L = float(norm(v))
            if L < 2.2:
                continue
            unit = v / L
            perp = np.array([-unit[1], unit[0]])
            pt2 = None
            best2 = 0.0028
            for sign in (-1.0, 1.0):
                for off in (0.7, 1.2):
                    if off > 0.35 * L:
                        continue
                    c = np.clip(pa + 0.5 * v + sign * off * perp, -30.0, 30.0)
                    d_km = float(norm(c - pa) + norm(pb - c) - L)
                    if d_km < 0.02:
                        continue
                    hits_new = np.union1d(pop.hits(pa, c), pop.hits(c, pb))
                    old_hits = net.links[(a2, b2)]
                    lost_mask = (net.count[old_hits] == 1) & (~np.isin(old_hits, hits_new))
                    lost_m = float(pop.w[old_hits[lost_mask]].sum()) if lost_mask.any() else 0.0
                    gain_m = float(pop.w[hits_new[uncov[hits_new]]].sum()) if len(hits_new) else 0.0
                    eff2 = min(gain_m - lost_m, rem) / (d_km + 0.08)
                    if eff2 > best2:
                        best2, pt2 = eff2, c
            if pt2 is not None:
                r = net.append(pt2)
                cand_links = (set(net.links) - {edge(a2, b2)}) | {edge(a2, r), edge(r, b2)}
                d, br, length, _, _, _ = backbone.stats(net.xy, cand_links)
                if d <= dmax and br <= bmax * max(length, EPS):
                    if net.change([edge(a2, b2)], [edge(a2, r), edge(r, b2)]):
                        core.add(r)
                        accepted = True
                        break
                net.pop_unused()
        if not accepted:
            break




def swap_backbone_edges(net, backbone, dmax, bmax, max_swaps=24):
    """1-for-1 and 1-for-2 topological edge swaps on the backbone to eliminate historical MST legacy long edges."""
    for _ in range(max_swaps):
        p = np.asarray(net.xy)
        edges_desc = sorted(
            net.links.keys(),
            key=lambda e: (-float(norm(p[e[0]] - p[e[1]])), e),
        )
        swapped = False
        active = sorted({u for e in net.links for u in e})
        if len(active) < 4:
            break
        act_arr = np.asarray(active, dtype=np.intp)
        dist_mat = cdist(p[act_arr], p[act_arr])

        for e in edges_desc[:35]:
            if e not in net.links:
                continue
            u, v = e
            old_len = float(norm(p[u] - p[v]))
            if old_len < 2.0:
                break
            rem_links = set(net.links) - {e}
            # Quick connectivity check
            G = nx.Graph()
            G.add_nodes_from(range(backbone.k))
            G.add_edges_from(rem_links)
            if not nx.is_connected(G):
                comps = list(nx.connected_components(G))
                if len(comps) != 2:
                    continue
                c0 = np.asarray(sorted(comps[0] & set(active)), dtype=np.intp)
                c1 = np.asarray(sorted(comps[1] & set(active)), dtype=np.intp)
                if not len(c0) or not len(c1):
                    continue
                sub_d = cdist(p[c0], p[c1])
                flat = np.argsort(sub_d, axis=None)[:24]
                cands = []
                for fidx in flat:
                    i0, i1 = divmod(int(fidx), len(c1))
                    if sub_d[i0, i1] < old_len - 0.15:
                        cands.append((float(sub_d[i0, i1]), int(c0[i0]), int(c1[i1])))
            else:
                # Removing e leaves graph connected, likely violates detour or creates bridges.
                # Find shortest non-existing edges near endpoints or across newly created bridges.
                bridges_after = list(nx.bridges(G))
                cand_pairs = set()
                # Pairs crossing new bridges (cut partitions)
                if bridges_after:
                    for bu, bv in bridges_after[:6]:
                        G.remove_edge(bu, bv)
                        left = nx.node_connected_component(G, bu)
                        G.add_edge(bu, bv)
                        c0 = np.asarray(sorted(left & set(active)), dtype=np.intp)
                        c1 = np.asarray(sorted((set(active) - left)), dtype=np.intp)
                        if len(c0) and len(c1):
                            sd = cdist(p[c0], p[c1])
                            for fidx in np.argsort(sd, axis=None)[:8]:
                                i0, i1 = divmod(int(fidx), len(c1))
                                a, b = int(c0[i0]), int(c1[i1])
                                if sd[i0, i1] < old_len - 0.15 and edge(a, b) not in net.links and edge(a, b) != e:
                                    cand_pairs.add((float(sd[i0, i1]), edge(a, b)))
                # Also try short edges between 2-hop neighborhoods of u and v
                nu = {u} | set(net.adj[u]) - {v}
                nv = {v} | set(net.adj[v]) - {u}
                for a in nu:
                    for b in nv:
                        if a == b:
                            continue
                        ab = edge(a, b)
                        if ab in net.links or ab == e:
                            continue
                        L_ab = float(norm(p[a] - p[b]))
                        if L_ab < old_len - 0.15:
                            cand_pairs.add((L_ab, ab))
                cands = [(l, ab[0], ab[1]) for l, ab in sorted(cand_pairs)[:20]]

            best_swap = None
            for new_len, a, b in cands:
                if edge(a, b) in net.links or a == b:
                    continue
                if old_len - new_len < 0.15:
                    continue
                cand_links = rem_links | {edge(a, b)}
                d, br, length, _, _, _ = backbone.stats(net.xy, cand_links)
                if d <= dmax and br <= bmax * max(length, EPS):
                    # Also check population bonus tie-break
                    saving = old_len - new_len
                    if best_swap is None or saving > best_swap[0]:
                        best_swap = (saving, a, b)
            if best_swap is not None:
                _, a, b = best_swap
                net.change([e], [edge(a, b)])
                swapped = True
                break
        if not swapped:
            break
    # Re-planarize after swaps so any crossings become real junctions
    xy, links = planarize(net.xy, net.links)
    return Network(net.pop, xy, links)


def bridge_spurs_to_prune_backbone(net, backbone, core, target, dmax, bmax, max_merges=18):
    """Turn dead-end coverage spurs into dual-use chords that allow deleting much longer backbone edges!"""
    floor = min(target, net.mass)
    for _ in range(max_merges):
        p = np.asarray(net.xy)
        spur_nodes = [u for u in range(len(net.xy)) if u not in core and len(net.adj[u]) >= 1]
        if not spur_nodes:
            break
        # Find candidate long edges on the backbone (candidate deletions)
        long_edges = sorted(
            [e for e in net.links if float(norm(p[e[0]] - p[e[1]])) >= 3.5],
            key=lambda e: (-float(norm(p[e[0]] - p[e[1]])), e),
        )[:25]
        if not long_edges:
            break

        # Find short bridges from spur nodes to any non-adjacent node (prefer other components / distant graph distance)
        active = sorted({u for e in net.links for u in e})
        sn_arr = np.asarray(spur_nodes, dtype=np.intp)
        ac_arr = np.asarray(active, dtype=np.intp)
        D = cdist(p[sn_arr], p[ac_arr])

        # Compute current graph distances between active nodes quickly
        G = nx.Graph()
        G.add_edges_from(net.links.keys())
        for a, b in net.links.keys():
            G[a][b]['w'] = float(norm(p[a] - p[b]))

        short_chords = []
        for idx_s, s in enumerate(spur_nodes):
            order = np.argsort(D[idx_s])
            cnt = 0
            for idx_t in order:
                t = int(ac_arr[idx_t])
                if t == s or edge(s, t) in net.links:
                    continue
                L_st = float(D[idx_s, idx_t])
                if L_st > 4.2 or L_st < 0.08:
                    continue
                try:
                    gd = nx.shortest_path_length(G, s, t, weight='w')
                except Exception:
                    continue
                if gd > max(2.2 * L_st, L_st + 4.0):
                    short_chords.append((L_st, s, t, gd))
                    cnt += 1
                    if cnt >= 2:
                        break
        short_chords.sort(key=lambda x: (x[0] - 0.12 * x[3], x[0]))
        merged = False
        for L_st, s, t, _ in short_chords[:22]:
            # Try adding (s, t) and deleting the longest redundant edge e with len(e) > L_st + 0.6
            for e in long_edges:
                L_e = float(norm(p[e[0]] - p[e[1]]))
                if L_e <= L_st + 0.55:
                    break
                if e == edge(s, t):
                    continue
                # Fast coverage check before stats
                old_hits = net.links[e]
                lost_unique = old_hits[net.count[old_hits] == 1]
                new_hits = net.pop.hits(p[s], p[t])
                if len(lost_unique):
                    really_lost = lost_unique[~np.isin(lost_unique, new_hits)]
                    lost_m = float(net.pop.w[really_lost].sum()) if len(really_lost) else 0.0
                else:
                    lost_m = 0.0
                gain_m = float(net.pop.w[new_hits[net.count[new_hits] == 0]].sum()) if len(new_hits) else 0.0
                if net.mass - lost_m + gain_m + 1e-10 < floor:
                    continue
                cand_links = (set(net.links) - {e}) | {edge(s, t)}
                d, br, length, _, _, _ = backbone.stats(net.xy, cand_links)
                if d <= dmax and br <= bmax * max(length, EPS):
                    if net.change([e], [edge(s, t)], floor):
                        core.add(s)
                        core.add(t)
                        merged = True
                        break
            if merged:
                break
        if not merged:
            break
    return net


def relax_full_graph(net, backbone, k, target, dmax, bmax, sweeps=3):
    """Jointly relax ALL non-peak vertices (backbone junctions, bend points, and spur nodes)
    while strictly maintaining coverage >= floor, detour <= dmax, and cut_off <= bmax.
    """
    floor = min(target, net.mass)
    for _ in range(sweeps):
        improved = 0.0
        for u in range(k, len(net.xy)):
            nbs = sorted(net.adj[u])
            if not nbs:
                continue
            here = net.xy[u].copy()
            pts = np.asarray([net.xy[v] for v in nbs])
            remove = [edge(u, v) for v in nbs]

            if len(nbs) == 1:
                # Retract dead-end tip as far as coverage allows
                lo, hi = 0.0, 1.0
                best_pt = None
                for _ in range(9):
                    mid = 0.5 * (lo + hi)
                    pt = pts[0] + mid * (here - pts[0])
                    if net.change(remove, remove, floor, (u, pt)):
                        best_pt = pt
                        hi = mid
                        # revert to test further? net.change already moved it; update here!
                        here = pt
                    else:
                        lo = mid
                if best_pt is not None:
                    improved += float(norm(pts[0] - best_pt))
                continue

            if len(nbs) == 2:
                a, b = nbs
                old_l = float(norm(pts[0] - here) + norm(pts[1] - here))
                direct_l = float(norm(pts[0] - pts[1]))
                if old_l - direct_l < 0.012:
                    continue
                # First try complete straightening (delete u)
                cand_links = (set(net.links) - set(remove)) | {edge(a, b)}
                d, br, length, _, _, _ = backbone.stats(net.xy, cand_links)
                if d <= dmax and br <= bmax * max(length, EPS):
                    if net.change(remove, [edge(a, b)], floor):
                        improved += (old_l - direct_l)
                        continue
                # Otherwise pull u partially toward chord midpoint
                mid_ab = 0.5 * (pts[0] + pts[1])
                for frac in (0.7, 0.4, 0.2):
                    pt = np.clip(here + frac * (mid_ab - here), -30.0, 30.0)
                    new_l = float(norm(pts[0] - pt) + norm(pts[1] - pt))
                    if old_l - new_l < 0.012:
                        continue
                    old_xy = net.xy[u]
                    net.xy[u] = pt
                    d, br, length, _, _, _ = backbone.stats(net.xy, net.links)
                    net.xy[u] = old_xy
                    if d <= dmax and br <= bmax * max(length, EPS):
                        if net.change(remove, remove, floor, (u, pt)):
                            improved += (old_l - new_l)
                            break
                continue

            # deg >= 3: pull toward Weiszfeld median
            goal = median(pts, here, 18)
            old_l = float(norm(pts - here).sum())
            goal_l = float(norm(pts - goal).sum())
            if old_l - goal_l < 0.018:
                continue
            for frac in (1.0, 0.6, 0.3):
                pt = np.clip(here + frac * (goal - here), -30.0, 30.0)
                if float(norm(pts - pt).min()) < 0.015:
                    continue
                new_l = float(norm(pts - pt).sum())
                if old_l - new_l < 0.012:
                    continue
                old_xy = net.xy[u]
                net.xy[u] = pt
                d, br, length, _, _, _ = backbone.stats(net.xy, net.links)
                net.xy[u] = old_xy
                if d <= dmax and br <= bmax * max(length, EPS):
                    if net.change(remove, remove, floor, (u, pt)):
                        improved += (old_l - new_l)
                        break
        if improved < 0.08:
            break
    return net


def build_network(people, peaks, city=None):
    city = {} if city is None else city
    p = np.clip(np.asarray(peaks, dtype=float).reshape(-1, 2), -30.0, 30.0)
    k = len(p)
    population = Population(people)
    tau = 1350.0 + 0.000185 * population.total
    raw = population.raw
    hard = float(population.w[raw >= tau].sum())
    softened = float(population.w @ np.clip((raw / tau - 0.95) / 0.10, 0, 1))
    target = min(0.768, max(0.538, max(hard - 0.001, softened) + 0.031))
    real_near = baseline_value(city, 'people_near')
    real_detour = baseline_value(city, 'mean_detour')
    real_cut = baseline_value(city, 'cut_off_share')
    if real_near is not None and 0 <= real_near < 1:
        target = min(0.99999, real_near + 0.028)
    target = min(float(population.w.sum()), target)
    detour = 1.352 if real_detour is None else min(1.365, max(1.001, real_detour - 0.060))
    bridge = 0.018 if real_cut is None else max(0.0, min(0.022, real_cut - 0.018))
    dmax = detour + 0.006
    bmax = bridge + 0.0008
    backbone = Backbone(p, population, detour, bridge)
    if k < 2:
        return {'nodes': p.tolist(), 'links': [], 'peaks': list(range(k))}
    best = None
    candidates = []
    for discount in (0.27, 0.56):
        candidates.append(start_tree(p, population, discount))
    candidates.append(tsp_ring(p))
    for nodes, edges in candidates:
        net = backbone.augment(Network(population, nodes, edges))
        backbone.prune(net)
        net = swap_backbone_edges(net, backbone, dmax, bmax, max_swaps=24)
        optimize_backbone_geometry(net, backbone, k, dmax, bmax, rounds=4)
        backbone.prune(net)
        d, b, length, _, _, _ = backbone.stats(net.xy, net.links)
        penalty = 3000 * max(0, d - dmax) + 7000 * max(0, b / max(length, EPS) - bmax)
        estimate = length + 640 * max(0, target - net.mass) + penalty
        if best is None or estimate < best[0]:
            best = (estimate, net)
    net = best[1]
    core = set(range(len(net.xy)))
    bend_backbone_for_coverage(net, backbone, target, dmax, bmax, core)
    cover(net, min(target + 0.001, float(population.w.sum())), core)
    polish_spurs(net, core, target)
    bridge_spurs_to_prune_backbone(net, backbone, core, target, dmax, bmax, max_merges=18)
    nodes, links = planarize(net.xy, net.links)
    final = Network(population, nodes, links)
    if final.mass + 1e-10 < min(target, net.mass):
        final = net
    backbone.prune(final, min(target, final.mass))
    relax_full_graph(final, backbone, k, target, dmax, bmax, sweeps=3)
    backbone.prune(final, min(target, final.mass))
    used = set(range(k))
    for a, b in final.links:
        used.add(a)
        used.add(b)
    order = sorted(used)
    ids = {u: i for i, u in enumerate(order)}
    return {
        'nodes': [[round(float(x), 8) for x in final.xy[u]] for u in order],
        'links': [[ids[a], ids[b]] for a, b in sorted(final.links)],
        'peaks': list(range(k)),
    }


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as source:
        city = json.load(source)
    network = build_network(city['people'], city['peaks'], city)
    with open(sys.argv[2], 'w', encoding='utf-8') as destination:
        json.dump(network, destination, allow_nan=False, separators=(',', ':'))

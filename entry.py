"""Railway designer: dense candidate mesh, then greedy pruning.

Build a candidate network from the peaks plus population-weighted grid
nodes (Delaunay + k-nearest edges), then repeatedly delete the
least valuable track per km, where value is unique people covered,
detour usage and bridge-creation risk, subject to keeping people
coverage, mean detour and cut-off share inside fixed targets.
Deterministic; no internet; no stored networks.
"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial.distance import cdist

P_TARGET, D_TARGET, C_TARGET = 0.74, 1.36, 0.045

def candidate(city, h=2.5, pop_frac=0.001, snap_r=1.2, max_edge=3.6, knn=6):
    X = np.asarray(city["people"], float); P = np.asarray(city["peaks"], float)
    thresh = X[:, 2].sum() * pop_frac
    tree = cKDTree(X[:, :2]); grid = []
    coords = np.arange(-30 + h / 2, 30, h)
    for x in coords:
        for y in coords:
            idx = tree.query_ball_point([x, y], snap_r)
            if not idx: continue
            pop = X[idx, 2].sum()
            if pop < thresh: continue
            c = (X[idx, :2] * X[idx, 2:3]).sum(0) / pop
            if np.hypot(*(P - c).T).min() < 0.7: continue
            grid.append(c)
    kept = []
    for c in grid:
        if kept and np.hypot(*(np.array(kept) - c).T).min() < 0.8: continue
        kept.append(c)
    nodes = np.vstack([P] + ([np.array(kept)] if kept else []))
    edges = set()
    tri = Delaunay(nodes)
    for t in tri.simplices:
        for a, b in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]:
            edges.add((min(int(a), int(b)), max(int(a), int(b))))
    t2 = cKDTree(nodes)
    d, idx = t2.query(nodes, k=min(knn + 1, len(nodes)))
    for a in range(len(nodes)):
        for b in idx[a][1:]:
            edges.add((min(a, int(b)), max(a, int(b))))
    edges = [e for e in edges if np.linalg.norm(nodes[e[0]] - nodes[e[1]]) <= max_edge]
    for a in range(len(P)):
        for b in idx[a][1:5]:
            edges.append((min(a, int(b)), max(a, int(b))))
    M = minimum_spanning_tree(cdist(nodes, nodes)).tocoo()
    for a, b in zip(M.row, M.col):
        edges.append((min(int(a), int(b)), max(int(a), int(b))))
    return nodes, np.array(sorted(set(edges)))

class Opt:
    def __init__(self, city, nodes, edges):
        self.X = np.asarray(city["people"], float); self.P = np.asarray(city["peaks"], float)
        self.nodes = nodes.copy(); self.edges = edges.copy()
        self.npeaks = len(self.P)
        self.active = np.ones(len(edges), bool)
        a = self.nodes[self.edges[:, 0]]; b = self.nodes[self.edges[:, 1]]
        self.elen = np.linalg.norm(a - b, axis=1)
        tree = cKDTree(self.X[:, :2]); self.ecells = []
        for (u, v) in self.edges:
            a, b = self.nodes[u], self.nodes[v]; ab = b - a; L = np.linalg.norm(ab)
            idx = set()
            for t in np.linspace(0, 1, max(3, int(L / 0.5) + 1)):
                idx.update(tree.query_ball_point(a + ab * t, 1.0))
            keep = []
            for i in idx:
                p = self.X[i, :2]
                t = max(0.0, min(1.0, (p - a) @ ab / (L * L))) if L > 0 else 0
                if np.linalg.norm(p - (a + ab * t)) <= 1.0: keep.append(i)
            self.ecells.append(np.array(keep, int))
        self.cover = np.zeros(len(self.X), int)
        for e in range(len(self.edges)):
            self.cover[self.ecells[e]] += 1
    def set_active(self, e, val):
        if self.active[e] == val: return
        self.active[e] = val
        self.cover[self.ecells[e]] += 1 if val else -1
    def length(self):
        return float(self.elen[self.active].sum())
    def main_component(self):
        adj = [[] for _ in range(len(self.nodes))]
        for ei in np.where(self.active)[0]:
            a, b = self.edges[ei]; adj[a].append(b); adj[b].append(a)
        seen = {0}; stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen: seen.add(v); stack.append(v)
        return seen
    def detour_and_usage(self):
        e = self.edges[self.active]; w = self.elen[self.active]
        G = csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                       shape=(len(self.nodes), len(self.nodes)))
        D, pred = dijkstra(G, indices=list(range(self.npeaks)), return_predecessors=True)
        if not np.isfinite(D[:, :self.npeaks]).all():
            return 9.9, np.zeros(len(self.edges))
        eu = cdist(self.P, self.P); iu = np.triu_indices(self.npeaks, 1)
        det = float(np.mean(D[iu[0], iu[1]] / eu[iu]))
        emap = {tuple(x): i for i, x in enumerate(self.edges)}
        usage = np.zeros(len(self.edges))
        for i in range(self.npeaks):
            for j in range(i + 1, self.npeaks):
                wt = 1.0 / eu[i, j]; cur = j; guard = 0
                while cur != i and cur >= 0 and guard < 1000:
                    p = pred[i, cur]
                    if p < 0: break
                    ei = emap.get((min(p, cur), max(p, cur)))
                    if ei is not None: usage[ei] += wt
                    cur = p; guard += 1
        return det, usage
    def cutoff(self):
        adj = [[] for _ in range(len(self.nodes))]
        act = np.where(self.active)[0]
        for ei in act:
            a, b = self.edges[ei]; adj[a].append((b, ei)); adj[b].append((a, ei))
        disc = [-1] * len(self.nodes); low = [0] * len(self.nodes); timer = [0]; br = set()
        sys.setrecursionlimit(1000000)
        def dfs(u, pe):
            disc[u] = low[u] = timer[0]; timer[0] += 1
            for v, ei in adj[u]:
                if ei == pe: continue
                if disc[v] == -1:
                    dfs(v, ei); low[u] = min(low[u], low[v])
                    if low[v] > disc[u]: br.add(ei)
                else:
                    low[u] = min(low[u], disc[v])
        for s in range(len(self.nodes)):
            if disc[s] == -1 and adj[s]: dfs(s, -1)
        part = [-1] * len(self.nodes); comp = 0
        for s in range(len(self.nodes)):
            if part[s] >= 0 or not adj[s]: continue
            stack = [s]; part[s] = comp
            while stack:
                u = stack.pop()
                for v, ei in adj[u]:
                    if ei in br: continue
                    if part[v] < 0: part[v] = comp; stack.append(v)
            comp += 1
        held = [0] * comp
        for q in range(self.npeaks):
            if part[q] >= 0: held[part[q]] += 1
        tadj = [[] for _ in range(comp)]
        for ei in br:
            a, b = self.edges[ei]
            tadj[part[a]].append((part[b], self.elen[ei], ei))
            tadj[part[b]].append((part[a], self.elen[ei], ei))
        total = self.npeaks; low_km = 0.0; seen = [False] * comp; strand = {}
        for s in range(comp):
            if seen[s]: continue
            order = []; par = {s: -1}; pw = {}; pei = {}; stack = [s]; seen[s] = True
            while stack:
                u = stack.pop(); order.append(u)
                for v, w, ei in tadj[u]:
                    if v not in par:
                        par[v] = u; pw[v] = w; pei[v] = ei; seen[v] = True; stack.append(v)
            below = {u: held[u] for u in order}
            for u in reversed(order):
                p = par[u]
                if p >= 0:
                    below[p] += below[u]
                    if 0 < below[u] < total:
                        low_km += pw[u]; strand[pei[u]] = min(below[u], total - below[u])
        return (low_km / self.length() if self.length() else 0), strand
    def metrics(self):
        det, usage = self.detour_and_usage()
        cut, strand = self.cutoff()
        main = self.main_component()
        loose = [int(e) for e in np.where(self.active)[0] if self.edges[e][0] not in main]
        for e in loose: self.cover[self.ecells[e]] -= 1
        people = float(self.X[self.cover > 0, 2].sum() / self.X[:, 2].sum())
        length = float(sum(self.elen[e] for e in np.where(self.active)[0] if self.edges[e][0] in main))
        for e in loose: self.cover[self.ecells[e]] += 1
        if length > 0: cut = cut * self.length() / length
        return {"length": length, "people": people, "detour": det, "cutoff": cut,
                "usage": usage, "strand": strand, "loose": loose}
    def bridge_creation(self):
        n = len(self.nodes); adj = [[] for _ in range(n)]
        act = list(np.where(self.active)[0])
        for ei in act:
            a, b = self.edges[ei]; adj[a].append((b, ei)); adj[b].append((a, ei))
        parent = [-1] * n; pedge = [-1] * n; depth = [0] * n; order = []
        tree_edges = set()
        for s in range(n):
            if parent[s] != -1 or not adj[s]: continue
            parent[s] = s; stack = [s]
            while stack:
                u = stack.pop(); order.append(u)
                for v, ei in adj[u]:
                    if parent[v] == -1:
                        parent[v] = u; pedge[v] = ei; depth[v] = depth[u] + 1
                        tree_edges.add(ei); stack.append(v)
        sub = [1 if i < self.npeaks else 0 for i in range(n)]
        for u in reversed(order):
            if parent[u] != u and parent[u] >= 0: sub[parent[u]] += sub[u]
        def root(u):
            while parent[u] != u: u = parent[u]
            return u
        tot = {}
        for i in range(n):
            if parent[i] >= 0: tot[root(i)] = sub[root(i)]
        def strands(u):
            t = tot.get(root(u), 0); return 0 < sub[u] < t
        cover_count = {ei: 0 for ei in tree_edges}; cover_xor = {ei: 0 for ei in tree_edges}
        diff = [0] * n; xord = [0] * n
        for ei in act:
            if ei in tree_edges: continue
            a, b = self.edges[ei]
            x, y = a, b
            while depth[x] > depth[y]: x = parent[x]
            while depth[y] > depth[x]: y = parent[y]
            while x != y: x = parent[x]; y = parent[y]
            l = x
            diff[a] += 1; diff[b] += 1; diff[l] -= 2
            xord[a] ^= (ei + 1); xord[b] ^= (ei + 1)
        for u in reversed(order):
            if parent[u] != u and parent[u] >= 0:
                ei = pedge[u]; cover_count[ei] = diff[u]; cover_xor[ei] = xord[u]
                diff[parent[u]] += diff[u]; xord[parent[u]] ^= xord[u]
        creation = np.zeros(len(self.edges))
        for ei in tree_edges:
            if cover_count[ei] == 1:
                sole = cover_xor[ei] - 1
                if sole >= 0:
                    a, b = self.edges[ei]; child = a if parent[a] == b else b
                    if strands(child): creation[sole] += self.elen[ei]
                    if strands(child): creation[ei] += self.elen[sole]
        return creation
    def net(self):
        return {"nodes": self.nodes.tolist(),
                "links": [list(map(int, e)) for e in self.edges[self.active]],
                "peaks": list(range(self.npeaks))}

def design(city):
    nodes, edges = candidate(city)
    o = Opt(city, nodes, edges)
    total_pop = o.X[:, 2].sum()
    m = o.metrics()
    for e in m["loose"]: o.set_active(e, False)
    protected = set()
    while True:
        m = o.metrics()
        uniq = np.zeros(len(o.edges))
        for e in np.where(o.active)[0]:
            cells = o.ecells[e]
            if len(cells): uniq[e] = o.X[cells[o.cover[cells] == 1], 2].sum() / total_pop
        creation = o.bridge_creation()
        d_slack = max(D_TARGET - m["detour"], 0.01)
        c_slack = max(C_TARGET - m["cutoff"], 0.002)
        value = (uniq * 1000.0 + m["usage"] * (0.02 / d_slack)
                 + creation / max(m["length"], 1.0) * (0.05 / c_slack)) / o.elen
        crit = set(m["strand"].keys())
        act = [int(e) for e in np.where(o.active)[0] if e not in crit and e not in protected]
        if not act: break
        act.sort(key=lambda e: value[e])
        deleted = 0
        for e in act[:60]:
            o.set_active(e, False)
            m2 = o.metrics()
            if m2["people"] >= P_TARGET and m2["detour"] <= D_TARGET and m2["cutoff"] <= C_TARGET:
                deleted += 1
                for le in m2["loose"]: o.set_active(le, False)
            else:
                o.set_active(e, True); protected.add(e)
        protected.clear()
        if deleted == 0:
            more = 0
            for e in act[60:200]:
                o.set_active(e, False)
                m2 = o.metrics()
                if m2["people"] >= P_TARGET and m2["detour"] <= D_TARGET and m2["cutoff"] <= C_TARGET:
                    more += 1
                    for le in m2["loose"]: o.set_active(le, False)
                else:
                    o.set_active(e, True); protected.add(e)
            if more == 0: break
    return o.net()

def main():
    city = json.load(open(sys.argv[1]))
    net = design(city)
    json.dump(net, open(sys.argv[2], "w"))

if __name__ == "__main__":
    main()

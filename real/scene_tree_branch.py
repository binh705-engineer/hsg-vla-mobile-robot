#!/usr/bin/env python3
"""Branching scene-graph tree of a map's regions, top-down: the regions are linked as on the floor (places_topo.json
neighbours); the tree starts at the region in the middle of the floor graph (smallest hop distance to the farthest
region) and grows outward breadth-first; the one corridor loop is closed by a dashed link. Objects hang under their
region as leaves. python3 real/scene_tree_branch.py results/real/maps/<map>  -> scene_tree_branch.{dot,png,pdf}"""
import json, re, subprocess, sys
from collections import deque
from pathlib import Path
d = Path(sys.argv[1])
P = json.loads((d / 'places_topo.json').read_text())
O = {o['id']: o for o in json.loads((d / 'scene_graph_mapframe.json').read_text())['objects']}
num = lambda s: int(re.sub(r'\D', '', s) or 0)
def bfs(s):
    dist = {s: 0}; par = {s: None}; q = deque([s]); order = []
    while q:
        u = q.popleft(); order.append(u)
        for v in sorted(P[u]['neighbours'], key=num):
            if v not in dist:
                dist[v] = dist[u] + 1; par[v] = u; q.append(v)
    return dist, par, order
root = min(P, key=lambda s: (max(bfs(s)[0].values()), num(s)))
dist, par, order = bfs(root)
col = {'door': '#cfe3ff', 'junction': '#ffd9b3', 'segment': '#e2f0d9', 'end': '#e2f0d9'}
ocol = {'chair': '#f4b6b6', 'table': '#b9cff5', 'bench': '#fbe0a8', 'cabinet': '#d9c3a8', 'plant': '#b8e3c0',
        'shelf': '#d6c0ef', 'trash_bin': '#d0d0d0', 'elevator': '#ffcf99', 'door': '#9fc3ff'}
L = ['digraph G { rankdir=TB; nodesep=0.12; ranksep=0.9; splines=line;',
     'node [fontname="DejaVu Sans", fontsize=15, style="filled,rounded", shape=box, margin="0.1,0.05", penwidth=1.3]; edge [penwidth=1.6, arrowhead=none, color="#c00000"];',
     'building [label="Floor 2", fillcolor="#444444", fontcolor=white, fontsize=26];',
     f'building -> "{root}";']
for pid in order:
    p = P[pid]
    L.append(f'"{pid}" [label="{pid}", fillcolor="{col[p["kind"]]}", fontsize=19];')
    if par[pid]:
        L.append(f'"{par[pid]}" -> "{pid}";')
    for oid in p['objects']:
        o = O[oid]
        name = f'room {oid[-3:]}\\ndoor' if o['category'] == 'door' else f'{o["category"]}\\n{oid.split("_")[-1]}'
        L.append(f'"{oid}" [label="{name}", fillcolor="{ocol.get(o["category"], "#eeeeee")}", fontsize=12];')
        L.append(f'"{pid}" -> "{oid}" [color="#777777", penwidth=1.0];')
seen = set()
for u in P:                       # links of the floor graph not in the tree (the corridor loop): dashed
    for v in P[u]['neighbours']:
        if par.get(v) != u and par.get(u) != v and (v, u) not in seen:
            seen.add((u, v)); L.append(f'"{u}" -> "{v}" [style=dashed, constraint=false, color="#c00000"];')
L.append('}')
(d / 'scene_tree_branch.dot').write_text('\n'.join(L))
for fmt, extra in (('png', ['-Gdpi=100']), ('pdf', [])):
    subprocess.run(['dot', f'-T{fmt}', *extra, str(d / 'scene_tree_branch.dot'), '-o', str(d / f'scene_tree_branch.{fmt}')], check=True)
print('root', root, 'loop links', sorted(seen), d / 'scene_tree_branch.png')

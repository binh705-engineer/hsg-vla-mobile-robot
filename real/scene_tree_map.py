#!/usr/bin/env python3
"""Vertical 3-level scene-graph tree (floor -> regions -> objects, like real/scene_tree.py but top-down) of a map's regions: Floor -> every region (also the empty ones) -> its objects.
python3 real/scene_tree_map.py results/real/maps/<map>   (needs places_topo.json + scene_graph_mapframe.json from
real/build_places_map.py). Writes scene_tree_v.{dot,png,pdf} in that folder. Drawn by graphviz from the json."""
import json, re, subprocess, sys
from pathlib import Path
d = Path(sys.argv[1])
P = json.loads((d / 'places_topo.json').read_text())
O = {o['id']: o for o in json.loads((d / 'scene_graph_mapframe.json').read_text())['objects']}
num = lambda s: int(re.sub(r'\D', '', s) or 0)
kord = {'door': 0, 'junction': 1, 'segment': 2, 'end': 2}
order = sorted(P, key=lambda k: (kord[P[k]['kind']], num(k)))
col = {'door': '#cfe3ff', 'junction': '#ffd9b3', 'segment': '#e2f0d9', 'end': '#e2f0d9'}
ocol = {'chair': '#f4b6b6', 'table': '#b9cff5', 'bench': '#fbe0a8', 'cabinet': '#d9c3a8', 'plant': '#b8e3c0',
        'shelf': '#d6c0ef', 'trash_bin': '#d0d0d0', 'elevator': '#ffcf99', 'door': '#9fc3ff'}
L = ['digraph G { rankdir=TB; nodesep=0.12; ranksep=1.6; splines=line;',
     'node [fontname="DejaVu Sans", fontsize=16, style="filled,rounded", shape=box, margin="0.15,0.06", penwidth=1.3]; edge [penwidth=1.3, arrowsize=0.6];',
     'building [label="Floor 2", fillcolor="#444444", fontcolor=white, fontsize=28, width=2.6, height=0.9];']
for pid in order:
    p = P[pid]
    lab = pid
    L.append(f'"{pid}" [label="{lab}", fillcolor="{col[p["kind"]]}", fontsize=20];')
    L.append(f'building -> "{pid}";')
    for oid in p['objects']:
        o = O[oid]
        name = f'room {oid[-3:]} door' if o['category'] == 'door' else f'{o["category"]} {oid.split("_")[-1]}'
        L.append(f'"{oid}" [label="{name.replace(" ", chr(92) + "n", 1)}", fillcolor="{ocol.get(o["category"], "#eeeeee")}", fontsize=13];')
        L.append(f'"{pid}" -> "{oid}";')
L.append('}')
(d / 'scene_tree_v.dot').write_text('\n'.join(L))
for fmt, extra in (('png', ['-Gdpi=110']), ('pdf', [])):
    subprocess.run(['dot', f'-T{fmt}', *extra, str(d / 'scene_tree_v.dot'), '-o', str(d / f'scene_tree_v.{fmt}')], check=True)
print(d / 'scene_tree_v.png')

"""Scene graph as a tree: building -> places -> objects (graphviz dot). python3 real/scene_tree.py"""
import json, subprocess
sd = 'results/real/iphone1_v'
P = json.load(open(f'{sd}/places_topo.json'))
O = {o['id']: o for o in json.load(open(f'{sd}/scene_owlv2-base/scene_graph.json'))['objects']}
desc = {'door_211': 'in front of room 211', 'seg_1': 'north corridor', 'junction_1': 'main junction',
        'seg_4': 'east corridor', 'door_210': 'in front of room 210', 'seg_5': 'east end',
        'seg_3': 'junction -> 212', 'door_212': 'in front of room 212', 'junction_2': 'west junction',
        'seg_2': 'west end', 'door_213': 'in front of room 213', 'seg_6': 'west wing (elevators, round table)'}
order = list(desc)
col = {'door': '#cfe3ff', 'junction': '#ffd9b3', 'segment': '#e2f0d9', 'end': '#e2f0d9'}
ocol = {'chair': '#f4b6b6', 'table': '#b9cff5', 'bench': '#fbe0a8', 'cabinet': '#d9c3a8', 'plant': '#b8e3c0',
        'shelf': '#d6c0ef', 'trash_bin': '#d0d0d0', 'elevator': '#ffcf99', 'door': '#9fc3ff'}
L = ['digraph G { rankdir=LR; nodesep=0.18; ranksep=2.2; node [fontname="DejaVu Sans", fontsize=20, style="filled,rounded", shape=box, width=2.6, height=0.75, margin="0.25,0.12", penwidth=1.5]; edge [penwidth=1.6, arrowsize=0.9];',
     'building [label="Floor 2", fillcolor="#444444", fontcolor=white, fontsize=34, width=3.2, height=1.4];']
for pid in order:
    p = P[pid]
    L.append(f'"{pid}" [label="{pid}", fillcolor="{col[p["kind"]]}", fontsize=26, width=3.0, height=1.0];')
    L.append(f'building -> "{pid}";')
    for oid in p['objects']:
        o = O[oid]
        name = f'room {oid[-3:]} door' if o['category'] == 'door' else f'{o["category"]} {oid.split("_")[-1]}'
        L.append(f'"{oid}" [label="{name}", fillcolor="{ocol.get(o["category"], "#eeeeee")}"];')
        L.append(f'"{pid}" -> "{oid}";')
L.append('}')
open(f'{sd}/scene_tree.dot', 'w').write('\n'.join(L))
subprocess.run(['dot', '-Tpng', '-Gdpi=110', f'{sd}/scene_tree.dot', '-o', f'{sd}/scene_tree.png'], check=True)
subprocess.run(['dot', '-Tpdf', f'{sd}/scene_tree.dot', '-o', f'{sd}/scene_tree.pdf'], check=True)

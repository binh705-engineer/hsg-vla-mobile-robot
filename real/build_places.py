# Draw/save corridor-shape places for the real scene graph: python3 real/build_places.py  (writes results/real/iphone1_v/places_topo.{png,json})
import sys,json; sys.path.insert(0,'.'); sys.path.insert(0,'real')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from hsgvla.occupancy import OccMap
from hsgvla.scene import Scene
from hsgvla.closed_loop import Planner
from hsgvla import hallway_graph as H
import topo_places as T
m=OccMap('/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/hallway_map.yaml')
sc=Scene.from_json(json.load(open('results/real/iphone1_v/scene_owlv2-base/scene_graph.json')))
pl=Planner(m,sc)
places,label,sk=T.build(pl,sc); H.attach(places,label,pl,sc.objects)
for p in places: print(p.pid,p.kind,[round(c,1) for c in p.center],len(p.cells),p.objects)
RED='--no-line' not in sys.argv
S=3; base=np.full((m.h,m.w,3),205,np.uint8); base[m.free]=255; base[m.occ]=0
pal=[(230,159,0),(86,180,233),(0,158,115),(240,228,66),(0,114,178),(213,94,0),(204,121,167),(150,150,150),(120,200,120),(200,120,120),(120,120,200),(200,200,120)]
for i,p in enumerate(places):
    rc=pl.rc[p.cells]; col=np.array(pal[i%len(pal)]); base[rc[:,0],rc[:,1]]=(0.55*col+0.45*255).astype(np.uint8)
if RED: base[sk]=(200,0,0)
im=Image.fromarray(base).resize((m.w*S,m.h*S),Image.NEAREST); dr=ImageDraw.Draw(im)
F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22)
COL={'chair':(230,60,60),'table':(60,120,230),'bench':(240,160,30),'cabinet':(140,90,40),'plant':(40,170,70),'shelf':(150,60,200),'trash_bin':(90,90,90),'elevator':(255,120,0)}
VIEWS={o['id']:o['views'] for o in json.load(open('results/real/iphone1_v/scene_owlv2-base/objects.json'))['objects']}
f3=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
for o in sc.objects:
    r,c=m.to_cell(o.x,o.y)
    if o.category=='door':
        dr.rectangle([c*S-7,r*S-7,c*S+7,r*S+7],outline=(0,0,255),width=3); continue
    col=COL.get(o.category,(255,0,0)); dr.ellipse([c*S-7,r*S-7,c*S+7,r*S+7],fill=col,outline=(0,0,0))
    dr.text((c*S+9,r*S-8),f"{o.category} ({VIEWS.get(o.id,'')})",fill=tuple(int(v*0.7) for v in col),font=f3)
for p in places:
    r,c=m.to_cell(*p.center); dr.text((c*S-40,r*S-10),p.pid,fill=(0,0,0),font=F)
rr,cc=np.nonzero(m.free|m.occ); im=im.crop((cc.min()*S-20,rr.min()*S-20,cc.max()*S+20,rr.max()*S+20)); im.save('results/real/iphone1_v/places_topo.png' if RED else 'results/real/iphone1_v/places_topo_noline.png')
json.dump({p.pid:dict(kind=p.kind,center=[round(c,2) for c in p.center],objects=p.objects,neighbours=sorted(places[q].pid for q in p.neighbours)) for p in places},open('results/real/iphone1_v/places_topo.json','w'),indent=1)

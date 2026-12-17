import sys,json; sys.path.insert(0,'.')
import numpy as np
from PIL import Image
from hsgvla.occupancy import OccMap
M='/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/'
sd='results/real/iphone1_v'
m=OccMap(M+'hallway_map.yaml')
X0,X1,Y0,Y1=-18.0,-13.0,2.0,7.5     # alcove box
ZLO,ZHI=float(sys.argv[1]),float(sys.argv[2])
H,W=m.h,m.w
hits=np.zeros((H,W)); passes=np.zeros((H,W))
views=[json.loads(l) for l in open(sd+'/views.jsonl')]
used=0
for v in views:
    T=np.array(v['T_map_rgb']); cx,cy=T[0,3],T[1,3]
    if not (X0-3<cx<X1+3 and Y0-3<cy<Y1+3): continue
    d=np.array(Image.open(f"{sd}/{v['view']}_depth.png")).astype(np.float32)/1000
    K=np.array(v['K_depth']).reshape(3,3)
    vv,uu=np.mgrid[0:d.shape[0]:2,0:d.shape[1]:2]; z=d[vv,uu]; ok=(z>0.2)&(z<5)
    u,w,z=uu[ok],vv[ok],z[ok]
    P=np.stack([(u-K[0,2])*z/K[0,0],(w-K[1,2])*z/K[1,1],z,np.ones_like(z)])
    Q=(T@P)[:3]
    sel=(Q[2]>ZLO)&(Q[2]<ZHI)&(Q[0]>X0)&(Q[0]<X1)&(Q[1]>Y0)&(Q[1]<Y1)
    if sel.sum()<50: continue
    used+=1
    r0,c0=m.to_cell(cx,cy)
    for x,y in Q[:2,sel].T:
        r,c=m.to_cell(x,y)
        n=int(max(abs(r-r0),abs(c-c0)))
        if n>0:
            rr=np.round(np.linspace(r0,r,n+1)[:-2]).astype(int) if n>1 else np.array([],int)
            cc=np.round(np.linspace(c0,c,n+1)[:-2]).astype(int) if n>1 else np.array([],int)
            okk=(rr>=0)&(rr<H)&(cc>=0)&(cc<W); passes[rr[okk],cc[okk]]+=1
        if 0<=r<H and 0<=c<W: hits[r,c]+=1
print('views',used)
np.save('/tmp/claude-1000/s/670271262788/scratchpad/hits.npy',hits); np.save('/tmp/claude-1000/s/670271262788/scratchpad/passes.npy',passes)

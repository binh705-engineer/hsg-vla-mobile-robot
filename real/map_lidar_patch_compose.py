import sys; sys.path.insert(0,'.')
import numpy as np
from PIL import Image
from scipy import ndimage
from hsgvla.occupancy import OccMap
S='/tmp/claude-1000/s/670271262788/scratchpad/'
M='/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/'
m=OccMap(M+'hallway_map.yaml')
h=np.load(S+'hits.npy'); p=np.load(S+'passes.npy')
lo_occ=(h>=2)&(h>0.25*(h+p)); lo_free=(p>=2)&~lo_occ
cur=np.array(Image.open(M+'hallway_map.pgm')); bak=np.array(Image.open(M+'hallway_map.pgm.bak_20261213'))
TOP=5.9
R=np.zeros_like(cur,bool)
ra,ca=m.to_cell(-17.4,7.5); rb,cb=m.to_cell(-14.0,2.6); R[ra:rb,ca:cb]=True
R|=(cur!=bak)
ys=np.array([m.to_world(r,0)[1] for r in range(m.h)])[:,None]*np.ones((1,m.w))
K3=np.ones((3,3),bool)
free=(~R&(cur>=250)) | (R&(lo_free|(cur>=250))&(ys<TOP)&~lo_occ)
# fill small holes (depth gaps) in the free space
free|=R&ndimage.binary_fill_holes(free)&~lo_occ
# opening removes 1-2 cell fingers that leaked through gaps in the wall
op=ndimage.binary_opening(free,K3,iterations=1)
free=np.where(R,op,free)
lab,_=ndimage.label(free); rc=m.to_cell(-15.6,4.5); free=np.where(R,lab==lab[rc],free)
new=cur.copy(); new[R]=205; new[R&free]=254
near=ndimage.binary_dilation(free,K3)
new[R&lo_occ&near&(ys<TOP+0.05)]=0
edge=R&(new==205)&near
new[edge]=0
np.save(S+'new.npy',new)
r0,c0=m.to_cell(-19,7.5); r1,c1=m.to_cell(-12,0)
im=np.concatenate([cur[r0:r1,c0:c1],np.full((r1-r0,4),128,np.uint8),new[r0:r1,c0:c1]],1)
Image.fromarray(im).resize((im.shape[1]*5,im.shape[0]*5),Image.NEAREST).save(S+'new.png')
print((new!=cur).sum())

"""Select object-associated sparse points for the visual-hull search bounds."""
import cv2,numpy as np,pycolmap as c,sys
from pathlib import Path
root=Path(sys.argv[1]);model=c.Reconstruction(sys.argv[2]);masks={}
# Reproduce the initial, looser silhouette selection used for the robust
# search box, before the stricter foreground masks used for actual carving.
for p in (root/'lion-masks').glob('[0-9][0-9][0-9].png'):
 a=cv2.imread(str(p),0);b=cv2.morphologyEx(a,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)));n,l,stats,_=cv2.connectedComponentsWithStats(b)
 if n>1:b=np.uint8(l==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA])))*255
 masks[int(p.stem)]=cv2.dilate(b,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
pts=[];bg=[]
for p in model.points3D.values():
 n=m=0
 for ob in p.track.elements:
  im=model.images[ob.image_id];mask=masks.get(int(Path(im.name).stem))
  if mask is None:continue
  x,y=np.rint(im.points2D[ob.point2D_idx].xy/2).astype(int)
  if 0<=x<640 and 0<=y<360:n+=mask[y,x]>0;m+=1
 if n>=2 and n>=.7*m:pts.append(p.xyz)
 if m>=2 and n==0:bg.append(p.xyz)
ims=sorted([im for im in model.images.values() if im.has_pose],key=lambda im:im.name);C=np.array([im.projection_center() for im in ims])
np.savez_compressed(root/'lion-points.npz',object=np.array(pts),background=np.array(bg),camera=C)
print('Object-associated points:',len(pts))

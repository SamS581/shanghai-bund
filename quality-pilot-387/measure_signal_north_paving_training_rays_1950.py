"""Source-training-only projected neutral paving samples for stripe pitch/phase fitting.
Reserve57 excluded. Dense world ray sample to existing actual raised path, no scene change.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from PIL import Image,ImageDraw
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-night-calibrated-1934';O=J/'signal-north-pavement-audit-1943';D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')
s=bpy.context.scene;ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];iv=ob.matrix_world.inverted()
W,H,F=840,600,432.;f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f);origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618])
poly={50:[(0,443),(120,392),(240,362),(360,346),(420,382),(510,462),(650,598),(0,599)],56:[(0,480),(114,424),(232,381),(347,348),(410,395),(506,480),(620,599),(0,599)],62:[(172,395),(274,349),(382,340),(476,373),(600,463),(760,599),(85,599)]}
def w(p):return Vector((p[0],-p[2],p[1]))
out=[]
for i,points in poly.items():
 img=np.asarray(Image.open(A/f'dusk-reference-{i}-private.jpg').convert('RGB').resize((W,H)),float)/255;L=img@np.array([.2126,.7152,.0722]);m=Image.new('L',(W,H));ImageDraw.Draw(m).polygon(points,fill=255);valid=(np.asarray(m)>0)&(img.max(2)-img.min(2)<.14)&(L>.30)&(L<.82);C=D['C'][i];before=len(out)
 for y in range(340,599,3):
  for x in range(0,760,3):
   if not valid[y,x]:continue
   ray=f+(x-(W-1)/2)*r/F-(y-(H-1)/2)*u/F;ok,k,no,ix=ob.ray_cast(iv@w(C),iv.to_3x3()@w(ray).normalized(),distance=65)
   if not ok:continue
   v=ob.matrix_world@k;X=np.array([v.x,-v.y])-origin;q=X@t;ac=X@n
   if -29<q<29:out.append([i,q,ac,L[y,x],*img[y,x],x,y])
 print(i,'samples',len(out)-before,flush=True)
np.save(O/'training-neutral-world-rays-private.npy',np.array(out));print('total',len(out))

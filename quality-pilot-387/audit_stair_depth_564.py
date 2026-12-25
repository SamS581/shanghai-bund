"""Extract existing cross-supported *training* stereo in the discovered
river-side steps. Retain 3D samples below the main walking floor; distinguish
real support from estimated geometry. No whole-photo holdout pixels."""
import numpy as np,json
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/stairs-profile-564');m=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -77<q['cameraLocalM'][2]<-40]
def ground(x,z):
 a,b,c=m['planeYXZ'];y=a*x+b*z+c
 for q in m['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
Pall=[];Lall=[];Qall=[];Sall=[]
for i,q in enumerate(poses):
 id=q['id'];d=np.load(Path('capture/depth')/(id+'.npz'));H,W=d['shape'];z=d['depth'];idx=d['index'];y,x=np.divmod(idx,W);lon=(x+.5)/W*2*np.pi;lat=(.5-(y+.5)/H)*np.pi;r=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);P=r@np.array(q['rotationCameraToWorld']).T*z[:,None]+np.array(q['cameraLocalM'])
 L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));I=np.array(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'));l=L[np.minimum((y+.5)/H*L.shape[0],L.shape[0]-1).astype(int),np.minimum((x+.5)/W*L.shape[1],L.shape[1]-1).astype(int)];rgb=I[np.minimum((y+.5)/H*I.shape[0],I.shape[0]-1).astype(int),np.minimum((x+.5)/W*I.shape[1],I.shape[1]-1).astype(int)]
 g=ground(P[:,0],P[:,2]);sel=(d['agree']>=1)&(z<22)&(P[:,0]>7)&(P[:,0]<13)&(P[:,2]>-67)&(P[:,2]<-54)&(P[:,1]>g-2.2)&(P[:,1]<g+.2)&np.isin(l,[0,1,2,3,4])
 Pall.append(P[sel]);Lall.append(l[sel]);Qall.append(rgb[sel]);Sall.append(np.full(sel.sum(),i))
P=np.concatenate(Pall);L=np.concatenate(Lall);RGB=np.concatenate(Qall);S=np.concatenate(Sall)
# Require separate camera depth maps to corroborate any point within 18cm.
from scipy.spatial import cKDTree
tree=cKDTree(P);near=tree.query_ball_point(P,.18);keep=np.array([np.any(S[j]!=S[i]) for i,j in enumerate(near)])
rawCount=len(P);P,L,RGB,S=P[keep],L[keep],RGB[keep],S[keep];D=P[:,1]-ground(P[:,0],P[:,2]);np.savez_compressed(p/'stair-depth-private.npz',P=P,L=L,RGB=RGB,S=S,delta=D)
r={'trainingCameraCount':len(poses),'samples':len(P),'rawPairSupportedSamples':rawCount,'belowMainFloorBy30Cm':int((D<-.3).sum()),'belowMainFloorBy60Cm':int((D<-.6).sum()),'labels':{int(k):int(v) for k,v in zip(*np.unique(L,return_counts=True))},'limits':'Pair-supported samples with separate-camera 18cm corroboration in narrow survey region. Includes multiple surfaces and occlusion, no stair model selected.'};(p/'stair-depth-report.json').write_text(json.dumps(r,indent=2));print(r)
# Diagnostic planar coverage: depth residual versus route position, colored by x.
from PIL import ImageDraw
w,h=1100,460;im=Image.new('RGB',(w,h),(248,248,248));draw=ImageDraw.Draw(im)
for zz in range(-67,-53):
 u=int((zz+67)/13*(w-80))+55;draw.line((u,20,u,h-40),fill='#dedede');draw.text((u-8,h-32),str(zz),fill='black')
for v0 in np.arange(-2.0,.21,.2):
 v=int((.2-v0)/2.4*(h-65))+20;draw.line((55,v,w-25,v),fill='#dedede');draw.text((5,v-4),f'{v0:.1f}',fill='black')
for q,d in zip(P,D):
 u=int((q[2]+67)/13*(w-80))+55;v=int((.2-d)/2.4*(h-65))+20;f=np.clip((q[0]-7)/6,0,1);col=(int(255*f),int(100*(1-f)),int(255*(1-f)));draw.ellipse((u-1,v-1,u+1,v+1),fill=col)
im.save(p/'stair-depth-profile-private.jpg',quality=95)

"""Training-only actual stereo evidence for north-end western staircase
and landing, adjacent to walking strip. Separate measured elevation/points
from inferred geometry. No user walking permission or holdout fitting.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');d=p/'north-plaza-814';d.mkdir(exist_ok=True);m=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def gy(x,z):
 a,b,c=m['planeYXZ'];y=a*x+b*z+c
 for q in m['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
tr=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -202<q['cameraLocalM'][2]<-160]
P=[];L=[];S=[];RGB=[]
for i,q in enumerate(tr):
 id=q['id'];a=np.load(Path('capture/depth')/(id+'.npz'));h,w=a['shape'];v,u=np.divmod(a['index'],w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;r=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=r@np.array(q['rotationCameraToWorld']).T*a['depth'][:,None]+np.array(q['cameraLocalM'])
 lab=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));rgb=np.asarray(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'));lab=lab[np.minimum((v+.5)/h*lab.shape[0],lab.shape[0]-1).astype(int),np.minimum((u+.5)/w*lab.shape[1],lab.shape[1]-1).astype(int)];rgb=rgb[np.minimum((v+.5)/h*rgb.shape[0],rgb.shape[0]-1).astype(int),np.minimum((u+.5)/w*rgb.shape[1],rgb.shape[1]-1).astype(int)]
 delta=X[:,1]-gy(X[:,0],X[:,2]);sel=(a['agree']>=1)&(a['depth']<40)&(X[:,0]>-28)&(X[:,0]<5)&(X[:,2]>-224)&(X[:,2]<-160)&(delta>-3.5)&(delta<5.)&np.isin(lab,[0,1,2,3,4,5])
 P.append(X[sel]);L.append(lab[sel]);RGB.append(rgb[sel]);S.append(np.full(sel.sum(),i))
P,L,RGB,S=map(np.concatenate,(P,L,RGB,S));N=len(P)
T=cKDTree(P);nn=T.query_ball_point(P,.22);keep=np.array([np.any(S[q]!=S[i]) for i,q in enumerate(nn)])
P,L,RGB,S=P[keep],L[keep],RGB[keep],S[keep];D=P[:,1]-gy(P[:,0],P[:,2]);np.savez_compressed(d/'depth-815-private.npz',P=P,L=L,RGB=RGB,S=S,delta=D)
r={'trainingCameras':len(tr),'rawStaticPairSupported':N,'distinctCameraCorroborated':len(P),'elevationResidualPercentilesM':np.percentile(D,[0,5,25,50,75,95,100]).tolist(),'boundsXZM':[[float(P[:,0].min()),float(P[:,0].max())],[float(P[:,2].min()),float(P[:,2].max())]],'labels':{int(k):int(v) for k,v in zip(*np.unique(L,return_counts=True))},'limits':'Measured static stereo points separately corroborated within 22cm; vertical values relative to existing main promenade ground model. Need actual stair edge triangulation and robust target segmentation.'};(d/'depth-815-public.json').write_text(json.dumps(r,indent=2))
# Top view XY (horizontal X/Z). Color is height relative to main walking floor.
W=1320;H=800;I=Image.new('RGB',(W,H),'#202329');dr=ImageDraw.Draw(I)
def pix(x,z):return (int((z+224)/64*(W-100))+50,int((5-x)/33*(H-65))+30)
for z in range(-220,-159,5):
 u,v=pix(-28,z);dr.line([(u,30),(u,H-35)],fill='#4b5058');dr.text((u-8,H-30),str(z),fill='white')
for x in range(-25,5,5):
 u,v=pix(x,-224);dr.line([(50,v),(W-50,v)],fill='#4b5058');dr.text((5,v),str(x),fill='white')
for q,e in zip(P,D):
 u,v=pix(q[0],q[2]);k=np.clip((e+3)/6,0,1);col=(int(255*k),int(180*(1-abs(2*k-1))),int(255*(1-k)));dr.ellipse((u-1,v-1,u+1,v+1),fill=col)
dr.text((60,5),'Route Z along horizontal; west X along vertical; blue low, green mid, red high relative to main floor',fill='white');I.save(d/'depth-top-815-private.jpg',quality=93)
# Profile by x, color z, showing potential broad step elevations.
W,H=1100,500;I=Image.new('RGB',(W,H),'#1d2125');dr=ImageDraw.Draw(I)
for x in range(-25,5,5):
 u=int((x+28)/33*(W-100))+50;dr.line((u,25,u,H-40),fill='#55575a');dr.text((u-7,H-28),str(x),fill='white')
for e in range(-3,6):
 v=int((5-e)/8.5*(H-65))+25;dr.line((50,v,W-50,v),fill='#55575a');dr.text((5,v),str(e),fill='white')
for q,e in zip(P,D):
 if not -213<q[2]<-190:continue
 u=int((q[0]+28)/33*(W-100))+50;v=int((5-e)/8.5*(H-65))+25;k=np.clip((q[2]+213)/23,0,1);col=(int(255*k),170,int(255*(1-k)));dr.point((u,v),fill=col)
I.save(d/'depth-profile-815-private.jpg',quality=93);print(r,flush=True)

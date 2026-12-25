"""Conservative fixed-plane far city texture atlas on actual exported map
meshes. Require nearby 976 independently supported axial depth, building
semantic mask, consistent color across two anchor sources. No heldout image
used; no new geometry invented. Dusk-only candidate; actual test required."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt,minimum_filter
from functools import lru_cache
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'longitudinal-map-979';out=p/'longitudinal-context-1007';out.mkdir(exist_ok=True)
G=json.load(open(d/'actual-context-997-private.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'}
A=[]
for f in sorted((p/'longitudinal-far-hires-1003').glob('*-depth-private.npz')):
 a=np.load(f);sid=f.name.split('-')[1];q=poses[sid];v=a['crossSupported'];dep=a['depth'];dist,nn=distance_transform_edt(~v,return_indices=True);D=dep[tuple(nn)]
 A.append({'id':sid,'C':a['C'],'R':a['R'],'F':float(a['F']),'D':D,'near':dist.astype('f4'),'shape':v.shape,'rotation':np.asarray(q['rotationCameraToWorld']), 'Z':q['cameraLocalM'][2]})
@lru_cache(maxsize=3)
def data(sid):
 im=np.asarray(Image.open(Path('native-route-train')/(sid+'.jpg')).convert('RGB'))
 L=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));L=minimum_filter((L==2).astype('u1'),size=5,mode=('nearest','wrap'))>0
 return im,L
faces=[]
for o in G:
 if o['hideRender']:continue
 V=np.asarray(o['V']);cen=V.mean(0)
 for fi,ids in enumerate(o['F']):
  if len(ids)<3:continue
  pts=V[ids];N=np.cross(pts[1]-pts[0],pts[2]-pts[0]);norm=np.linalg.norm(N)
  if norm<1e-5:continue
  N/=norm
  if abs(N[1])>.1:continue
  if (pts.mean(0)-cen)@N<0:N=-N
  if max(abs((pts-pts[0])@N))>.25:continue
  T=np.cross([0,1,0],N);T/=np.linalg.norm(T);U=pts@T;low=pts[:,1].min();L=U.max()-U.min();H=pts[:,1].max()-low
  if L<8 or H<12:continue
  O=T*U.min()+N*np.mean(pts@N);O[1]=low
  C0=O+T*L*.5+[0,H*.5,0];refs=[];score=0
  for a in A:
   v=C0-a['C'];dist=np.linalg.norm(v);facing=-(v@N)/dist
   z=(v@a['R'].T)[2]
   if facing<.26 or z<75:continue
   b=(pts-a['C'])@a['R'].T;xy=b[:,:2]/np.maximum(b[:,2,None],.01)*a['F']+np.asarray(a['shape'][::-1])/2
   h,w=a['shape'];x0,y0=xy.min(0);x1,y1=xy.max(0)
   area=max(0,min(x1,w)-max(x0,0))*max(0,min(y1,h)-max(y0,0))
   if area<25:continue
   refs.append(a);score+=area*facing
  if len(refs)<2:continue
  faces.append({'object':o['object'],'fi':fi,'pts':pts,'N':N,'T':T,'O':O,'L':float(L),'H':float(H),'score':score,'refs':refs})
faces=sorted(faces,key=lambda q:-q['score'])[:30];print('1007 selected',[(q['object'],q['fi'],round(q['score'])) for q in faces],flush=True)
def sample(P,a):
 v=P-a['C'];w=v@a['R'].T;dep=w[...,2];F=a['F'];h,ww=a['shape'];x=np.rint(F*w[...,0]/np.maximum(dep,.01)+ww/2-.5).astype(int);y=np.rint(F*w[...,1]/np.maximum(dep,.01)+h/2-.5).astype(int)
 ok=(x>=0)&(x<ww)&(y>=0)&(y<h)&(dep>50)
 x=np.clip(x,0,ww-1);y=np.clip(y,0,h-1);ok&=(a['near'][y,x]<=5.6)&(np.abs(a['D'][y,x]-dep)<=np.maximum(9,.04*dep))
 dist=np.linalg.norm(v,axis=-1);rr=v@a['rotation'];u=np.mod(np.arctan2(rr[...,0],-rr[...,2])/(2*np.pi),1.);vv=.5-np.arcsin(np.clip(rr[...,1]/np.maximum(dist,.01),-1,1))/np.pi
 I,S=data(a['id']);lh,lw=S.shape;lab=S[np.clip((vv*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];ok&=lab
 col=cv2.remap(I,(u*I.shape[1]-.5).astype('f4'),(vv*I.shape[0]-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 return col,ok
rows=[]
for j,q in enumerate(faces):
 O,T,N,L,H=q['O'],q['T'],q['N'],q['L'],q['H'];W=min(416,max(64,int(L*6)));h=min(600,max(96,int(H*5)));U,V=np.meshgrid(np.linspace(0,L,W),np.linspace(H,0,h));P=O+U[...,None]*T+V[...,None]*[0,1,0]
 poly=np.c_[(q['pts']-O)@T/L*(W-1),(1-(q['pts'][:,1]-O[1])/H)*(h-1)];domain=np.zeros((h,W),'u1');cv2.fillPoly(domain,[np.rint(poly).astype('i4')],1);domain=domain>0
 colors=[];m=[]
 for a in q['refs']:
  c,v=sample(P,a);colors.append(c.astype('f4'));m.append(v&domain)
 c=np.stack(colors);m=np.stack(m);votes=np.zeros_like(m,dtype='u1')
 for i,a in enumerate(q['refs']):
  for k,b in enumerate(q['refs']):
   if i!=k and abs(a['Z']-b['Z'])>=30:votes[i]+=m[k]&(np.abs(c[i]-c[k]).mean(-1)<36)
 good=(votes>=1)&m;idx=int(np.argmax(good.sum((1,2))));valid=good[idx];frac=float(valid.sum()/max(1,domain.sum()))
 print('1007',j,q['object'],q['fi'],round(frac,3),int(valid.sum()),flush=True)
 if frac<.14 or valid.sum()<500:continue
 # Remove isolated support islands, feather valid edges; never fill holes.
 nc,labels,stats,cent=cv2.connectedComponentsWithStats(valid.astype('u1'),8);keep=np.zeros(nc,bool);keep[1:]=stats[1:,4]>=90;valid=keep[labels]
 if valid.sum()<500:continue
 alpha=np.minimum(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/3,1.)
 file=out/f'face-{j:02d}-1007-rgba.png';Image.fromarray(np.dstack([np.uint8(c[idx]),np.uint8(alpha*255)])).save(file)
 rows.append({'object':q['object'],'faceIndex':q['fi'],'planeOriginM':O.tolist(),'axisWorld':T.tolist(),'normalWorld':N.tolist(),'sizeM':[L,H],'sourceAnchorId':q['refs'][idx]['id'],'texture':str(file),'supportedTexels':int(valid.sum()),'coverage':float(valid.sum()/max(1,domain.sum()))})
(out/'manifest-1007-private.json').write_text(json.dumps({'faces':rows},indent=2));rep={'testedFaces':len(faces),'qualifiedFaces':len(rows),'qualifiedObjects':len(set(q['object'] for q in rows)),'corroboratedResampledTexels':sum(q['supportedTexels'] for q in rows),'limits':'Actual existing map geometry planes, sparse local independent stereo depth and two-source color gate. Source photo pixels not synthesized. No holdout colors used, actual visual test required.'};(out/'report-1007-public.json').write_text(json.dumps(rep,indent=2));print(rep)

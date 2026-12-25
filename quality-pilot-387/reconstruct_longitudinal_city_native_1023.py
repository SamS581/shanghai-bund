"""Targeted telephoto depth for the southern city cluster, using only original
training crops. Each source camera has its own calibrated rotation. Cross-
check independently swept anchor maps; no holdout colors or geometry used."""
import json,numpy as np,cv2,time,sys
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter
cv2.setNumThreads(1)
p=Path(__file__).resolve().parent;north='--north' in sys.argv;src=p/('north-context-1016' if north else 'south-finance-981');out=p/('north-city-native-1023' if north else 'south-city-native-1014');out.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];views={}
for q in json.load(open(src/('views-1016-private.json' if north else 'views-981-private.json'))):
 if q['role']!='train':continue
 C=np.array(q['C'],dtype='f4');R=np.array(q['R'],dtype='f4');F=q['F'];H,W=q['shape'];z=q['name']
 pose=min(poses,key=lambda a:np.linalg.norm(np.array(a['cameraLocalM'])-C));assert np.linalg.norm(np.array(pose['cameraLocalM'])-C)<.01
 Y,X=np.mgrid[:H,:W].astype('f4');ray=np.stack(((X+.5-W/2)/F,(Y+.5-H/2)/F,np.ones_like(X)),axis=-1)@R
 rr=ray@np.array(pose['rotationCameraToWorld'],dtype='f4');rr/=np.linalg.norm(rr,axis=-1,keepdims=True);u=np.mod(np.arctan2(rr[...,0],-rr[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(rr[...,1],-1,1))/np.pi
 L=np.array(Image.open(Path('capture/train')/(pose['id']+'-labels.png')));B=minimum_filter((L==2).astype('u1'),size=3,mode=('nearest','wrap'))>0
 B=B[np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]]
 im=np.array(Image.open(src/(z+'-private.png')).convert('RGB'));gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f4')/255.;mu=cv2.GaussianBlur(gray,(0,0),2.1);sd=np.sqrt(np.maximum(cv2.GaussianBlur(gray*gray,(0,0),2.1)-mu*mu,0)+.0015)
 feat=np.stack([gray,np.clip((gray-mu)/sd,-3,3)],-1)
 views[z]={'C':C,'R':R,'F':F,'I':im,'B':B,'G':feat,'ray':ray,'shape':(H,W)}
states={};depth=np.geomspace(480,1850,174) if north else np.geomspace(195,1100,174);x0,x1,y0,y1=(0,900,15,495) if north else (0,446,100,555)
for name in (['train--189','train--91','train-59','train-250'] if north else ['train-18','train-100','train-191','train-285']):
 t=time.time();a=views[name];C=a['C'];R=a['R'];F=a['F'];H,W=a['shape'];ray=a['ray'][y0:y1,x0:x1];feat=a['G'][y0:y1,x0:x1];mask=a['B'][y0:y1,x0:x1].copy()
 refs=[(k,v) for k,v in views.items() if k!=name and abs(v['C'][2]-C[2])>=(75 if north else 40)]
 # all candidate homographies, applied via reference axial coordinate
 pre=[(k,b,ray@b['R'].T,(C-b['C'])@b['R'].T) for k,b in refs]
 cost=np.empty((len(depth),*mask.shape),'f2');supports=np.empty_like(cost,dtype='u1')
 for i,D in enumerate(depth):
  P=ray*D+C;physical=((P[...,1]>12)&(P[...,1]<370)&(P[...,0]>45)&(P[...,0]<1000)&(P[...,2]<-520)&(P[...,2]>-1900)) if north else ((P[...,1]>12)&(P[...,1]<175)&(P[...,0]>75)&(P[...,0]<450)&(P[...,2]>480)&(P[...,2]<1050))
  cs=[];ss=[]
  for k,b,T,d in pre:
   V=T*D+d;Z=V[...,2];xx=(b['F']*V[...,0]/np.maximum(Z,.01)+W/2-.5).astype('f4');yy=(b['F']*V[...,1]/np.maximum(Z,.01)+H/2-.5).astype('f4')
   other=cv2.remap(b['G'],xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
   lab=cv2.remap(b['B'].astype('u1'),xx,yy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
   valid=physical&lab&(Z>100)&(xx>=2)&(xx<W-3)&(yy>=2)&(yy<H-3)
   e=.7*np.minimum(abs(feat[...,1]-other[...,1]),2.3)+.3*np.minimum(3*abs(feat[...,0]-other[...,0]),2.3)
   e=cv2.boxFilter(e,-1,(5,5),normalize=True)+np.where(valid,0.,1.7).astype('f4')
   cs.append(e);ss.append(valid)
  c=np.sort(np.stack(cs),axis=0);cost[i]=c[:3].mean(0);supports[i]=np.stack(ss).sum(0)
 idx=cost.argmin(0);ii,jj=np.indices(idx.shape);best=cost[idx,ii,jj].astype('f4');alt=np.full(idx.shape,np.inf,'f4')
 for j in range(len(depth)):alt=np.minimum(alt,np.where(abs(idx-j)>=5,cost[j],np.inf).astype('f4'))
 a0=cost[np.maximum(idx-1,0),ii,jj].astype('f4');a1=cost[np.minimum(idx+1,len(depth)-1),ii,jj].astype('f4');den=a0-2*best+a1;frac=np.clip(.5*(a0-a1)/np.maximum(den,1.e-6),-.5,.5);frac[(idx==0)|(idx==len(depth)-1)|(den<.003)]=0.
 D=(depth[idx]*np.exp(frac*np.log(depth[1]/depth[0]))).astype('f4');med=cv2.medianBlur(D,5)
 ok=mask&(best<.53)&(alt-best>.055)&(supports[idx,ii,jj]>=3)&(abs(D-med)<np.maximum(5,.024*med))&(idx>0)&(idx<len(depth)-1)
 full=np.full((H,W),np.nan,'f4');full[y0:y1,x0:x1]=np.where(ok,D,np.nan);states[name]=full
 np.savez_compressed(out/(name+'-unilateral-private.npz'),depth=full,C=C,R=R,F=F)
 print('1014',name,'unilateral',int(ok.sum()),'seconds',time.time()-t,flush=True)
rows=[];allworld=[];allrgb=[]
grid=Image.new('RGB',(W*2,H*4))
for i,(name,D) in enumerate(states.items()):
 a=views[name];C=a['C'];ys,xs=np.where(np.isfinite(D));P=C+a['ray'][ys,xs]*D[ys,xs,None];votes=np.zeros(len(P),'u1')
 for k,D2 in states.items():
  if k==name:continue
  b=views[k];V=(P-b['C'])@b['R'].T;zz=V[:,2];x=np.rint(b['F']*V[:,0]/np.maximum(zz,.01)+W/2-.5).astype(int);y=np.rint(b['F']*V[:,1]/np.maximum(zz,.01)+H/2-.5).astype(int);ok=(x>=0)&(x<W)&(y>=0)&(y<H)&(zz>100);x=np.clip(x,0,W-1);y=np.clip(y,0,H-1);err=np.full(len(P),1e6,'f4')
  for dx,dy in [(0,0),(-1,0),(1,0),(0,1),(0,-1)]:err=np.minimum(err,np.nan_to_num(abs(D2[np.clip(y+dy,0,H-1),np.clip(x+dx,0,W-1)]-zz),nan=1e6))
  votes+=ok&(err<np.maximum(5,.025*zz))
 m=votes>0;good=np.zeros((H,W),bool);good[ys[m],xs[m]]=True
 col=cv2.applyColorMap(np.uint8(np.clip((np.nan_to_num(D)-depth[0])/(depth[-1]-depth[0]),0,1)*255),cv2.COLORMAP_TURBO)[...,::-1];col[~good]=0
 Image.fromarray(col).save(out/(name+'-depth-private.png'));np.savez_compressed(out/(name+'-depth-private.npz'),depth=D,crossSupported=good,C=C,R=a['R'],F=a['F'])
 allworld.append(P[m]);allrgb.append(a['I'][ys[m],xs[m]]);rows.append({'cameraStationM':float(C[2]),'unilateral':int(len(P)),'crossSupported':int(m.sum()),'crossSupportedTwice':int((votes>=2).sum())})
 grid.paste(Image.fromarray(a['I']),(0,i*H));grid.paste(Image.fromarray(col),(W,i*H));print(rows[-1],flush=True)
grid.save(out/('proof-1023-private.jpg' if north else 'proof-1014-private.jpg'),quality=91)
np.savez_compressed(out/('world-points-1023-private.npz' if north else 'world-points-1014-private.npz'),points=np.concatenate(allworld),rgb=np.concatenate(allrgb))
(out/('report-1023-public.json' if north else 'report-1014-public.json')).write_text(json.dumps({'views':rows,'totalCrossSupported':sum(r['crossSupported'] for r in rows),'limits':f'Calibrated native {W}x{H} telephoto crops, each source has distinct pose, 174 log-depth planes with subplane minima; cross supported at 2.5% or 5m. Only selected longitudinal city crop building pixels. Not yet complete surface or a render.'},indent=2))

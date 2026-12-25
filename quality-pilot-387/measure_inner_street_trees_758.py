"""Find measured tree trunk/canopy support beside the mapped central road.
Only multi-view source vegetation depth, outside carriageway; no imported
tree envelopes or synthetic centers in the measurement."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
p=Path('quality-pilot-387');out=p/'street-inner-trees-758';out.mkdir(exist_ok=True);R=np.array(json.load(open(p/'central-road-728/mapped-cross-sections-728-private.json')))
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -50<q['cameraLocalM'][2]<155];P=[];C=[];S=[]
for i,q in enumerate(poses):
 id=q['id'];a=np.load(Path('capture/depth')/(id+'.npz'));h,w=a['shape'];v,u=np.divmod(a['index'],w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=ray@np.array(q['rotationCameraToWorld']).T*a['depth'][:,None]+q['cameraLocalM'];L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));V=np.clip(((v+.5)/h*L.shape[0]).astype(int),0,L.shape[0]-1);U=np.clip(((u+.5)/w*L.shape[1]).astype(int),0,L.shape[1]-1);lab=L[V,U];x,y,z=X.T;lo=np.interp(z,R[:,0],R[:,1]);hi=np.interp(z,R[:,0],R[:,2]);g=np.interp(z,R[:,0],R[:,3]);east=x-hi;west=lo-x;near=(east>7.0)&(east<19.0);far=(west>100.)&(west<101.);s=(z>-38)&(z<128)&(y>g+.3)&(y<g+10)&(lab==8)&(a['agree']>=1)&(a['depth']<65)&(near|far)
 if s.any():P.append(X[s]);C.append(np.full(s.sum(),i,'i4'));S.append(np.where(near[s],1,-1))
P=np.concatenate(P);C=np.concatenate(C);S=np.concatenate(S);np.savez_compressed(out/'street-tree-depth-private.npz',P=P.astype('f4'),camera=C,side=S);print('raw',len(P),flush=True)
g=np.interp(P[:,2],R[:,0],R[:,3]);dy=P[:,1]-g;rows=[]
for side in [1,-1]:
 s=(S==side)&(dy>.65)&(dy<3.0);X=P[s];cam=C[s]
 if len(X)==0:continue
 # Count independently observed cameras per 0.3m z/x bin. Peak criterion
 # needs evidence of low supporting vegetation, not only upper canopy.
 v=np.floor(X[:,[0,2]]/.3).astype('i4');a=np.unique(np.c_[v,cam],axis=0);uv,n=np.unique(a[:,:2],axis=0,return_counts=True);keep=n>=3;uv=(uv[keep]+.5)*.3;n=n[keep];bins=np.arange(-38,128.1,.3);hist=np.histogram(uv[:,1],bins,weights=np.minimum(n,8))[0];H=gaussian_filter1d(hist.astype(float),1.2);peak,_=find_peaks(H,distance=9,prominence=4,height=5)
 for j in peak:
  z=float((bins[j]+bins[j+1])/2);ok=abs(X[:,2]-z)<.7
  if ok.sum()<18 or len(np.unique(cam[ok]))<3:continue
  x=float(np.median(X[ok,0]));q=(S==side)&(abs(P[:,2]-z)<3.2)&(abs(P[:,0]-x)<2.5)
  if q.sum()<40:continue
  base=float(np.interp(z,R[:,0],R[:,3]));height=float(np.percentile(P[q,1]-base,90));high=np.unique(C[q])
  if height<3.0 or len(high)<4:continue
  rad=float(np.clip(np.percentile(np.linalg.norm(P[q][:,[0,2]]-[x,z],axis=1),80),1.1,3.0))
  rows.append({'side':side,'centerXYZ':[x,base,z],'heightM':height,'canopyRadiusM':rad,'lowIndependentCameras':len(np.unique(cam[ok])),'upperIndependentCameras':len(high),'lowSamples':int(ok.sum()),'allSamples':int(q.sum())})
 print('side',side,'low points',len(X),'supported cells',len(uv),'candidate peaks',len(peak),flush=True)
r={'trainingCameras':len(poses),'rawObservedVegetationPoints':len(P),'candidates':len(rows),'rows':rows,'limits':'Measured roadside vegetation support clusters; trunk center/height approximations require training photo overlay check. Do not select trees solely by density, nearby hedges may contaminate.'};(out/'tree-row-fit-private.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'},flush=True);print(rows,flush=True)
# Overlay inferred candidate trunk/height lines on independent training views.
for c in json.load(open(p/'central-road-718/manifest.json'))['sources']:
 if c['key'] not in ['view-15','view-40','view-60','view-100']:continue
 im=Image.open(p/'central-road-718'/(c['key']+'.jpg')).convert('RGB');w,h=im.size;f=c['intrinsicsNormalized'][0];pos=np.array(c['cameraWorldM']);R0=np.array(c['rotationWorldToCamera']);draw=ImageDraw.Draw(im)
 for i,q in enumerate(rows):
  x,y,z=q['centerXYZ'];Y=(np.array([[x,y,z],[x,y+q['heightM'],z]])-pos)@R0.T
  if (Y[:,2]<=0).any():continue
  uv=np.c_[(.5+f*Y[:,0]/Y[:,2])*w,(.5+f*Y[:,1]/Y[:,2])*h]
  if not (0<uv[0,0]<w and 0<uv[0,1]<h):continue
  draw.line([tuple(uv[0]),tuple(uv[1])],fill='cyan' if q['side']==1 else 'yellow',width=3);draw.text(tuple(uv[1]),str(i),fill='white')
 im=im.crop((0,int(h*.24),w,int(h*.76)));im.thumbnail((1400,800));im.save(out/(c['key']+'-tree-overlay-private.jpg'),quality=92)

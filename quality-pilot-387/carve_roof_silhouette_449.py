"""Conservative multiview visual-hull roof profile refinement on exact mapped
footprints. Trim only top perimeter where at least two independent original
training cameras see clear sky and no actual building-color support.
Preserve measured/published major landmarks, lower facade and footprint."""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');out=p/'roof-carving-449';out.mkdir(exist_ok=True);base=p/'physical-sources-442-east';vis=json.load(open(base/'visibility-report.json'))['objectNames'];poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'}
B=[q.copy() for q in json.load(open(p/'context-406.json'))['buildings'] if q['bank']=='east']+[q.copy() for q in json.load(open(p/'osm-extent-432/buildings-433.json'))['buildings']]
for f in ['stereo-context-412/silhouette-report.json','heights-439/report.json']:
 prior=json.load(open(p/f))['selected'];H={q['id']:q['estimatedNewHeightM'] for q in prior}
 for b in B:
  if b['id'] in H:b['height']=H[b['id']];b['source']='stereo height estimate'
sources=[]
for s in json.load(open(base/'manifest.json'))['sources']:
 if s['mode']!='dusk' or not s.get('photoId'):continue
 q=poses[s['photoId']];z=np.load(base/(s['key']+'-visibility.npz'));I=z['objectId'];D=z['distance'];h,w=I.shape;A=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((w,h),Image.Resampling.BOX))[...,3];K=np.asarray(s['intrinsicsNormalized']);R=np.asarray(s['rotationWorldToCamera']);Y,X=np.mgrid[:h,:w].astype('f4');ray=np.stack([((X+.5)/w-K[2])/K[0],((Y+.5)/h-K[3])/K[1],np.ones_like(X)],-1)@R;local=ray@np.asarray(q['rotationCameraToWorld']);nn=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/nn,-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture/train',q['id']+'-labels.png')));lab=cv2.remap(L,(u*L.shape[1]-.5).astype('f4'),(v*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 sky=(lab==10)&(A<70)&(ray[...,1]>.015);sky=cv2.erode(sky.astype('u1'),np.ones((5,5),'u1'))>0
 sources.append((s,I,D,A,sky))
# Evaluate physical top perimeter over closely spaced vertical levels.
result=[]
for b in B:
 h=float(b['height']);st=str(b.get('source',b.get('heightSource',''))).lower();key='solid east context '+b['id']
 if h<55 or key not in vis or ('estimate' not in st and 'candidate' not in st) or any(x in st for x in ['published','cvu','mapped height']):continue
 ring=np.asarray(b['ring']);profile=[]
 for a,c in zip(ring,np.roll(ring,-1,axis=0)):
  N=max(1,int(np.ceil(np.linalg.norm(c-a)/6.0)));profile.extend(a+(c-a)*t for t in np.linspace(0,1,N,endpoint=False))
 XZ=np.asarray(profile);lo=max(h*.80,h-24);levels=np.arange(h,lo-.1,-3.0);levels=np.r_[levels,lo] if levels[-1]>lo+.1 else levels
 V=np.stack([np.repeat(XZ[:,0],len(levels)),np.tile(levels-3.4,len(XZ)),np.repeat(XZ[:,1],len(levels))],-1);bycamera={}
 for s,I,D,A,sky in sources:
  C=np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);K=np.asarray(s['intrinsicsNormalized']);cam=(V-C)@R.T;distance=np.linalg.norm(V-C,axis=1);uv=(cam[:,:2]/np.maximum(cam[:,2,None],1e-6)*K[:2]+K[2:])*[I.shape[1],I.shape[0]];xy=np.floor(uv).astype('i4');valid=(cam[:,2]>10)&(xy[:,0]>=0)&(xy[:,0]<I.shape[1])&(xy[:,1]>=0)&(xy[:,1]<I.shape[0]);j=np.where(valid)[0];x=xy[j,0];y=xy[j,1];see=(I[y,x]==vis[key])|(I[y,x]==0)|(D[y,x]>=distance[j]-10)
  S=np.zeros(len(V),bool);A0=np.zeros(len(V),bool);S[j]=see&sky[y,x];A0[j]=see&(A[y,x]>160);orig=s['photoId']
  if orig not in bycamera:bycamera[orig]=(S,A0)
  else:bycamera[orig]=(bycamera[orig][0]|S,bycamera[orig][1]|A0)
 ns=np.stack([v[0] for v in bycamera.values()]).sum(0);nb=np.stack([v[1] for v in bycamera.values()]).sum(0);clear=(ns>=2)&(nb==0);clear=clear.reshape(len(XZ),len(levels));heights=np.full(len(XZ),h)
 for j in range(len(XZ)):
  # Only contiguous top sky evidence, never holes in side facades.
  i=0
  while i<len(levels)-1 and clear[j,i]:i+=1
  if i:heights[j]=levels[i]
 # Gentle perimeter smoothing, retain shape evidence rather than sawtooth.
 smooth=np.median(np.stack([np.roll(heights,-1),heights,np.roll(heights,1)]),axis=0);diff=h-smooth
 if (diff>=3).sum()<3 or np.mean(diff)<1.3:continue
 result.append({'id':b['id'],'originalHeightM':h,'ringSamplesXZ':XZ.tolist(),'roofProfileM':smooth.tolist(),'trimmedPerimeterSamples':int((diff>=3).sum()),'maxTrimM':float(diff.max()),'meanTrimM':float(diff.mean()),'minimumRoofM':float(smooth.min()),'limits':'Actual clear-sky source evidence only; roof not surveyed. Preserve exact mapped footprint, entire lower building.'});print(b['id'],h,'trim',round(diff.mean(),1),round(diff.max(),1),flush=True)
rep={'sourceCameras':len(set(s['photoId'] for s,*_ in sources)),'candidateRoofs':len(result),'results':result,'limits':'Conservative approximate roof silhouette only; all original whole-photo holdouts excluded. Candidate must render at independent positions before selection.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print('candidate roofs',len(result),flush=True)

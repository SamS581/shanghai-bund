"""Training-only cross-projected photometric coherence for different daylight
photo exposures. Exact physical object-ID and ray-depth consistency, robust
per-building median RGB ratios. Whole-photo holdouts never consulted.
Private owner input/derived pixels and pose manifests stay local."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');d=p/'private-day-sources-454';out=p/'private-day-coherent-465';out.mkdir(exist_ok=True)
S=json.load(open(d/'manifest.json'))['sources'];public=[q for q in json.load(open(p/'physical-sources-442-east/manifest.json'))['sources'] if q['mode']=='day'];assert len(S)==11 and len(public)==2
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def srgb(a):return np.where(a<=.0031308,12.92*a,1.055*np.maximum(a,0)**(1/2.4)-.055)
def read(s,folder):
 q=np.load(folder/(s['key']+'-visibility.npz'));D=q['distance'];I=q['objectId'];H,W=D.shape;A=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((W,H),Image.Resampling.BOX));return D,I,A
pub=[(q,*read(q,p/'physical-sources-442-east')) for q in public];report=[]
for s in S:
 D,I,A=read(s,d);H,W=D.shape;K=np.asarray(s['intrinsicsNormalized']);R=np.asarray(s['rotationWorldToCamera']);C=np.asarray(s['cameraWorldM']);y,x=np.mgrid[:H,:W].astype('f4');r=np.stack([((x+.5)/W-K[2])/K[0],((y+.5)/H-K[3])/K[1],np.ones_like(x)],-1)@R;r/=np.linalg.norm(r,axis=-1,keepdims=True);P=C+r*D[...,None]
 ok=(A[...,3]>192)&(I>0)&(D<3500)&(A[...,:3].mean(2)>35)&(A[...,:3].mean(2)<235);ratios=[];samples=0
 for t,Dt,It,B in pub:
  h,w=Dt.shape;kt=np.asarray(t['intrinsicsNormalized']);rt=np.asarray(t['rotationWorldToCamera']);V=P-np.asarray(t['cameraWorldM']);cam=V@rt.T;dist=np.linalg.norm(V,axis=-1);z=np.maximum(cam[...,2],1e-4);u=(cam[...,0]/z*kt[0]+kt[2])*w-.5;v=(cam[...,1]/z*kt[1]+kt[3])*h-.5;U=u.astype('f4');Vv=v.astype('f4')
  def pull(a,mode):return cv2.remap(a,U,Vv,mode,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
  B0=pull(B,cv2.INTER_LINEAR);I0=pull(It,cv2.INTER_NEAREST);D0=pull(Dt,cv2.INTER_NEAREST)
  g=ok&(cam[...,2]>140)&(u>=1)&(u<w-2)&(v>=1)&(v<h-2)&(I0==I)&(abs(D0-dist)<np.maximum(8,dist*.025))&(B0[...,3]>192)&(B0[...,:3].mean(2)>35)&(B0[...,:3].mean(2)<235)
  for i in np.unique(I[g]):
   m=g&(I==i)
   if m.sum()<40:continue
   a=lin(A[m,:3].astype('f4')/255.);b=lin(B0[m,:3].astype('f4')/255.);ra=np.median(b,axis=0)/np.maximum(np.median(a,axis=0),.01)
   if np.isfinite(ra).all():ratios.append(ra);samples+=int(m.sum())
 if len(ratios)>=4 and samples>=400:gain=np.clip(np.median(ratios,axis=0),.65,1.45)
 else:gain=np.ones(3)
 # Conservative half-strength logarithmic correction so one imperfect source
 # does not globally switch the appearance of the daylight scene.
 gain=np.sqrt(gain)
 I0=np.asarray(Image.open(s['sourceFile']).convert('RGBA')).copy();rgb=lin(I0[:,:,:3].astype('f4')/255.);rgb=srgb(np.clip(rgb*gain,0,1));I0[:,:,:3]=np.uint8(np.rint(np.clip(rgb,0,1)*255));I0[I0[:,:,3]==0,:3]=0;f=out/(s['key']+'.png');Image.fromarray(I0).save(f,compress_level=4);s['sourceFile']=str(f)
 report.append({'anonymousSource':s['key'],'correspondingTrainingPixels':samples,'matchedBuildingPairs':len(ratios),'linearHalfStrengthGain':gain.tolist()})
(out/'manifest.json').write_text(json.dumps({'sources':S,'limits':'Private masked owner photo sources after training-only exposure/white balance normalization; keep private.'},indent=2));rep={'sources':report,'trainingMatchedPixels':sum(q['correspondingTrainingPixels'] for q in report),'adjustedSources':sum(any(abs(x-1)>.001 for x in q['linearHalfStrengthGain']) for q in report),'limits':'Training actual city source agreement on authored geometry, no independent photometric survey, remaining three public whole-photo holdouts still unused for this candidate.'};(out/'aggregate-report.json').write_text(json.dumps(rep,indent=2));print(rep)

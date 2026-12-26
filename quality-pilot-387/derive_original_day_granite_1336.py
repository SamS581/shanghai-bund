"""Near-field granite relative microtexture from native public DAY training
frames using the corrected pedestrian-height 1140 camera poses. The older
494 texture was mapped with incorrect rig-height poses, and selected 496
uses dusk source. Extract only joint-free static slab interiors; measured
metric scale and relative radiance, not exact absolute albedo/BRDF."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
cv2.setNumThreads(1)
p=Path('quality-pilot-387');root=p/'north-context-1016/active-day-1104';out=root/'original-granite-1336';out.mkdir(exist_ok=True);Q=json.load(open(p/'day-train-pose-1140/source-poses-1140-private.json'));G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];sources={q['sourceIndex']:q for q in json.load(open(root/'original-day-ground-1334/manifest-private.json'))};assert all(q['matchedExistingSource'] and q['originalWidthScale']>2 for q in sources.values());N=128;span=.34;m=((np.arange(N)+.5)/N-.5)*span;U,V=np.meshgrid(m,m)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
records=[];accepted=[]
for i in range(6):
 q=Q[str(i)];assert q['qualifiedCandidate'];im=np.asarray(Image.open(root/'original-day-ground-1334'/sources[i]['filename']).convert('RGB'));h,w=im.shape[:2];assert (w,h)==(4032,3024);C=np.asarray(q['C']);R=np.asarray(q['R']);fx,fy,cx,cy=np.asarray(q['Knormalized'])*[w,h,w,h];cand=[]
 # Nearest bottom foreground only: these actual source views have fully
 # bare slabs below y~1000 except occasional band edges; avoid dark band
 # transitions with gradient line gate and color uniformity below.
 for u0 in [180,355,530,705,880,1055,1230,1375]:
  for v0 in [955,1025,1090]:
   u=u0*w/1536;v=v0*h/1152
   ray=np.array([(u-cx)/fx,(v-cy)/fy,1.])@R
   if ray[1]>=-.09:continue
   F=(gy(C[0],C[2])-C[1])/ray[1];hit=C+ray*F
   for _ in range(4):hit=C+ray*((gy(hit[0],hit[2])-C[1])/ray[1])
   if np.linalg.norm(hit-C)>10.:continue
   X=hit[0]+U;Z=hit[2]+V;P=np.stack([X,gy(X,Z),Z],-1);a=(P-C)@R.T;px=(fx*a[...,0]/a[...,2]+cx-.5).astype('f4');py=(fy*a[...,1]/a[...,2]+cy-.5).astype('f4')
   if px.min()<8 or px.max()>w-8 or py.min()<860*h/1152 or py.max()>h-8:continue
   # Measure native projection sampling singular value (actual source
   # resolution before bilinear remap). Require sufficient near-field data.
   duz,dux=np.gradient(px);dvz,dvx=np.gradient(py);tr=dux**2+duz**2+dvx**2+dvz**2;dt=(dux*dvz-duz*dvx)**2;smin=float(np.median(np.sqrt(np.maximum((tr-np.sqrt(np.maximum(tr**2-4*dt,0)))/2,0))))
   if smin<.56:continue
   J=cv2.remap(im,px,py,cv2.INTER_LINEAR);rgb=J.astype('f4')/255;lum=rgb@np.array([.2126,.7152,.0722]);mean=float(np.median(lum))
   if not .28<mean<.68 or float(np.median(rgb.max(-1)-rgb.min(-1)))>.10:continue
   # Reject mortar joints, stripe edges, cast-shadow boundaries using long
   # high-contrast line detections from the actual patch, not source holdouts.
   g=cv2.cvtColor(J,cv2.COLOR_RGB2GRAY);g2=cv2.GaussianBlur(g,(3,3),1.1);edge=cv2.Canny(g2,32,75);lines=cv2.HoughLinesP(edge,1,np.pi/180,35,minLineLength=72,maxLineGap=6)
   longest=max([np.linalg.norm(x[0,:2]-x[0,2:]) for x in lines],default=0.) if lines is not None else 0.
   # Large smooth variation implies nonuniform casting or stripe boundary.
   smooth=gaussian_filter(lum,15);spread=float(np.percentile(smooth,95)-np.percentile(smooth,5))
   if longest>80 or spread>.050:continue
   lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);L=lin@np.array([.2126,.7152,.0722]);lo=gaussian_filter(L,9);rel=np.clip(L/np.maximum(lo,.03),.62,1.38);rel/=np.median(rel);std=float(rel.std())
   if not .025<std<.36:continue
   score=smin*(1-min(spread/.055,.9))*(1-min(longest/180,.5));cand.append((score,{'source':i,'nativeCenterPx':[u,v],'worldCenterXZ':hit[[0,2]].tolist(),'sourcePixelsPerTexel':smin,'nativeRelativeRMS':std,'smoothSpread':spread,'longestEdgePx':float(longest),'distanceM':float(np.linalg.norm(hit-C))},J,rel))
 cand.sort(key=lambda x:x[0],reverse=True);chosen=[]
 for _,r,J,T in cand:
  if any(np.linalg.norm(np.asarray(r['worldCenterXZ'])-np.asarray(x['worldCenterXZ']))<.5 for x in chosen):continue
  idx=len(accepted);r['patchIndex']=idx;accepted.append((J,T));records.append(r);chosen.append(r);Image.fromarray(J).save(out/f'patch-{idx:02d}-private.png')
  if len(chosen)>=2:break
 print('source',i,'candidates',len(cand),'chosen',len(chosen),flush=True)
assert len(accepted)>=6,len(accepted)
# A regular 4x3 atlas with smooth patch joins. Selected actual source
# granite interiors are spatially distinct; repeat as material style only.
M=12;idx=[i%len(accepted) for i in range(M)];over=18;nrows=3;ncols=4;HH=nrows*N-(nrows-1)*over;WW=ncols*N-(ncols-1)*over;SUM=np.zeros((HH,WW),'f4');WGT=np.zeros_like(SUM);t=.5-.5*np.cos(np.linspace(0,np.pi,over))
for k,i in enumerate(idx):
 J,T=accepted[i];T=np.rot90(T,k%4);ix=k%ncols;iy=k//ncols;x=ix*(N-over);y=iy*(N-over);wx=np.ones(N);wy=np.ones(N)
 if ix:wx[:over]=t
 if ix<ncols-1:wx[-over:]=t[::-1]
 if iy:wy[:over]=t
 if iy<nrows-1:wy[-over:]=t[::-1]
 wt=wy[:,None]*wx[None,:];SUM[y:y+N,x:x+N]+=T*wt;WGT[y:y+N,x:x+N]+=wt
T=SUM/np.maximum(WGT,1e-8);T=np.concatenate([T,T[:,::-1]],1);T=np.concatenate([T,T[::-1]],0);T/=np.mean(T);Image.fromarray(np.uint8(np.clip(T*.5,0,1)*255+.5)).save(out/'day-granite-original-relative-1336.png')
proof=Image.new('RGB',(1200,320*((len(accepted)+3)//4)),'#222');dr=ImageDraw.Draw(proof)
for i,(J,T0) in enumerate(accepted):
 pic=Image.fromarray(J).resize((250,250),Image.Resampling.NEAREST);x=i%4*300;y=i//4*320;proof.paste(pic,(x,y));dr.text((x+3,y+255),f"train {records[i]['source']}, {records[i]['distanceM']:.1f}m",fill='white')
proof.save(out/'granite-source-patches-1336-private.jpg',quality=94)
rep={'patches':records,'distinctPatches':len(accepted),'patchExtentM':span,'texelM':span/N,'tileExtentM':[T.shape[1]*span/N,T.shape[0]*span/N],'tileSize':[T.shape[1],T.shape[0]],'sourceRelativeRMSMedian':float(np.median([q['nativeRelativeRMS'] for q in records])),'tileRelativeRMS':float(T.std()),'limits':'Original 4032x3024 public daylight training photos with corrected ground-level camera poses; high-frequency relative observed texture on actual clean slab interiors, metric scale approximate. Material repeat is not spatially exact paving survey, source absolute BRDF unknown.'};(out/'report-1336-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

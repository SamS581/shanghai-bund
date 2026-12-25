"""Independent physical height-patch candidate check against the five frozen
native source masks (not held-out benchmarks). A tall volume is only selected
for actual render trial if its new visible extent overlaps building pixels
from several distinct source positions."""
import cv2,json,numpy as np
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');r=json.load(open(p/'stereo-context-412/constrained-report.json'));bs={q['id']:q for q in json.load(open(p/'context-406.json'))['buildings']};cfg=[s for s in json.load(open(p/'physical-sources-403/manifest.json'))['sources'] if s['mode']=='dusk'];views=[]
for s in cfg:
 im=Image.open(s['sourceFile']).convert('RGBA');a=np.asarray(im.getchannel('A').resize((768,768),Image.Resampling.BILINEAR))>90
 views.append((s,a))
def mask(s,ring,h):
 W=H=768;C=np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);K=np.asarray(s['intrinsicsNormalized']);rr=np.asarray(ring);n=len(rr);P=np.concatenate([np.c_[rr[:,0],np.full(n,-3.4),rr[:,1]],np.c_[rr[:,0],np.full(n,-3.4+h),rr[:,1]]]);pc=(P-C)@R.T;P2=np.rint(np.stack([(pc[:,0]/np.maximum(pc[:,2],.01)*K[0]+K[2])*W,(pc[:,1]/np.maximum(pc[:,2],.01)*K[1]+K[3])*H],-1)).astype('i4');out=np.zeros((H,W),'u1')
 for j in range(n):
  ids=[j,(j+1)%n,n+(j+1)%n,n+j]
  if (pc[ids,2]>10).all():cv2.fillConvexPoly(out,P2[ids],1)
 if (pc[n:,2]>10).all():cv2.fillPoly(out,[P2[n:]],1)
 return out>0
keep=[];reject=[]
for r0 in r['acceptedHeightCandidates']:
 b=bs[r0['id']];fr=[]
 for s,a in views:
  old=mask(s,b['ring'],r0['oldHeightM']);new=mask(s,b['ring'],r0['estimatedNewHeightM']);added=new&~old
  if added.sum()<35:continue
  fr.append({'source':s['key'],'addedPixels':int(added.sum()),'actualBuildingMaskFraction':float((added&a).sum()/max(1,added.sum()))})
 med=float(np.median([q['actualBuildingMaskFraction'] for q in fr])) if fr else 0
 yes=len(fr)>=3 and med>.57 and sum(q['actualBuildingMaskFraction']>.5 for q in fr)>=3
 rec={**r0,'sourceMaskChecks':fr,'medianSourceBuildingMaskFraction':med,'acceptedForRenderTrial':yes}
 (keep if yes else reject).append(rec);print(r0['id'],round(med,2),yes)
(p/'stereo-context-412/silhouette-report.json').write_text(json.dumps({'selected':keep,'rejected':reject,'limits':'Native source training masks only. Added height over old map checked across multiple source cameras after independent reference-depth validation. Does not prove exact building identity or held-out image quality.'},indent=2));print('selected',len(keep))

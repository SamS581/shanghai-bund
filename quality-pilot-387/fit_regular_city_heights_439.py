"""Actual long-baseline stereo height refinement of existing mapped shells.
Use east and both oblique headings, split by original camera (never separate
crops of the same camera across fit/reservation). Keep explicit height tags
and measured major landmarks intact. Only propose heights with stable
independently reserved depth and actual visible silhouette support."""
import json,numpy as np,cv2,hashlib
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
p=Path('quality-pilot-387');out=p/'heights-439';out.mkdir(exist_ok=True)
B=[q.copy() for q in json.load(open(p/'context-406.json'))['buildings'] if q['bank']=='east']+[q.copy() for q in json.load(open(p/'osm-extent-432/buildings-433.json'))['buildings']]
prior=json.load(open(p/'stereo-context-412/silhouette-report.json'))['selected'];known={q['id']:q['estimatedNewHeightM'] for q in prior}
for b in B:
 if b['id'] in known:b['height']=known[b['id']];b['source']='prior independently supported stereo height candidate 413'
# Inferred non-mapped volume not eligible for height update, but physical
# source depth still represents it; shared city map only.
step=3.;origin=np.array([100.,-3000.]);shape=(2001,1101);img=np.zeros(shape,'i4')
def poly(r):return np.rint((np.asarray(r)-origin)/step).astype('i4')
for i,b in enumerate(B,1):cv2.fillPoly(img,[poly(b['ring'])],i)
dist,idx=distance_transform_edt(img==0,return_indices=True);nearest=img[tuple(idx)];D=[];C=[];H=[]
for heading,folder in [('east','dense-city-410'),('north','dense-oblique-north-438'),('south','dense-oblique-south-438')]:
 root=p/folder
 if not (root/'metrics.json').exists():continue
 meta=json.load(open(root/'metrics.json'))
 for row in meta['referenceViews']:
  i=row['id'];q=np.load(root/(i+'-east.npz'));valid=q['valid']&(q['agree']>=2);X=q['world'][valid];D.append(X);C.extend([i]*len(X));H.extend([heading]*len(X))
P=np.concatenate(D);cams,cam=np.unique(np.array(C),return_inverse=True);heads,hid=np.unique(np.array(H),return_inverse=True);camHold=np.asarray([int(hashlib.sha256(x.encode()).hexdigest()[:8],16)%5==2 for x in cams]);hold=camHold[cam];q=np.rint((P[:,[0,2]]-origin)/step).astype('i4');ok=(q[:,0]>=0)&(q[:,0]<shape[1])&(q[:,1]>=0)&(q[:,1]<shape[0]);P=P[ok];cam=cam[ok];q=q[ok];hid=hid[ok];hold=hold[ok];bid=nearest[q[:,1],q[:,0]];d=dist[q[:,1],q[:,0]]*step
# Prepare five east reference masks + oblique native source masks if present.
sources=[]
for s in json.load(open(p/'physical-sources-434-east/manifest.json'))['sources']:
 if s['mode']!='dusk':continue
 depth=np.load(p/'physical-sources-434-east'/(s['key']+'-visibility.npz'));I=depth['objectId'];D0=depth['distance'];H0,W0=I.shape;A=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((W0,H0),Image.Resampling.BOX))[...,3]>150
 sources.append((s,I,D0,A))
# Find projected added vertical extent of actual extruded footprint.
def mask(s,ring,h,shape):
 H,W=shape;C=np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);K=np.asarray(s['intrinsicsNormalized']);rr=np.asarray(ring);n=len(rr);V=np.concatenate([np.c_[rr[:,0],np.full(n,-3.4),rr[:,1]],np.c_[rr[:,0],np.full(n,-3.4+h),rr[:,1]]]);pc=(V-C)@R.T;P2=np.rint(np.stack([(pc[:,0]/np.maximum(pc[:,2],.01)*K[0]+K[2])*W,(pc[:,1]/np.maximum(pc[:,2],.01)*K[1]+K[3])*H],-1)).astype('i4');out=np.zeros((H,W),'u1')
 for j in range(n):
  k=[j,(j+1)%n,n+(j+1)%n,n+j]
  if (pc[k,2]>10).all():cv2.fillConvexPoly(out,P2[k],1)
 if (pc[n:,2]>10).all():cv2.fillPoly(out,[P2[n:]],1)
 return out>0
special=[np.asarray(a['axisXZ']) for a in json.load(open('release382/Full-scene/scene-manifest.json'))['upperLandmarks']['axes']];special.append(np.asarray(json.load(open('release382/Full-scene/scene-manifest.json'))['pearlLandmark']['axisXZ']))
centers=np.array([np.mean(b['ring'],axis=0) for b in B]);height=np.array([b['height'] for b in B],float);selected=[];rejected=[];candidates=[]
# Iterate only buildings that have elevated assigned depth.
for i,b in enumerate(B,1):
 source=str(b.get('heightSource',b.get('source',''))).lower();st=str(b.get('source','')).lower();h=float(b['height']);c=centers[i-1]
 if ('estimate' not in source and 'estimate' not in st and 'candidate' not in st) or any(x in st for x in ['cvu','published','mapped height']) or h>=150:continue
 if min(np.linalg.norm(c-a) for a in special)<95:continue
 flag=(bid==i)&(d<=9)&(P[:,1]>h+8)&(P[:,1]<400);fit=flag&~hold;test=flag&hold
 if fit.sum()<55 or test.sum()<14 or len(np.unique(cam[fit]))<5 or len(np.unique(cam[test]))<2:continue
 if ((d<5)&fit).sum()<30 or ((d<5)&test).sum()<7:continue
 h0=float(np.percentile(P[fit,1],88));h1=float(np.percentile(P[test,1],88));new=round(min(h0,h1)+3.4,1)
 if abs(h0-h1)>max(13,.12*new) or new<h+14:continue
 if np.ptp(P[fit,0])>100 or np.ptp(P[fit,2])>110:continue
 # If a known comparably tall tower is very near, stereo assignment may be
 # wrong. Reject unless most fit points land directly inside this footprint.
 distc=np.linalg.norm(centers-c,axis=1);near=(distc<48)&(distc>1)&(height>=max(70,new*.65));ifnear=bool(near.any())
 if ifnear and (((d<=1)&fit).sum()/max(1,fit.sum())<.65):continue
 checks=[]
 for s,I,dep,A in sources:
  old=mask(s,b['ring'],h,I.shape);now=mask(s,b['ring'],new,I.shape);add=now&~old
  C0=np.asarray(s['cameraWorldM']);approx=np.linalg.norm(np.array([c[0],new*.6,c[1]])-C0)
  visible=add&((I==0)|(dep>approx+20));N=int(visible.sum())
  if N<12:continue
  frac=float((visible&A).sum()/N);checks.append({'key':s['key'],'addedVisiblePixels':N,'actualBuildingMaskFraction':frac})
 f=[x['actualBuildingMaskFraction'] for x in checks];N=sum(x['addedVisiblePixels'] for x in checks)
 rec={'id':b['id'],'oldHeightM':h,'estimatedNewHeightM':new,'trainTop88M':h0,'reservedTop88M':h1,'trainPoints':int(fit.sum()),'reservedPoints':int(test.sum()),'fitCameras':len(np.unique(cam[fit])),'reservedCameras':len(np.unique(cam[test])),'fitHeadings':[str(heads[x]) for x in np.unique(hid[fit])],'sourceChecks':checks,'medianSilhouetteFraction':float(np.median(f)) if f else None,'addedVisiblePixels':N}
 candidates.append(rec)
 # Require three actual independent visible silhouettes, no broad false sky,
 # and meaningful effect. Existing estimated (not published) heights only.
 yes=len(f)>=3 and np.median(f)>=.72 and min(f)>=.45 and N>=55
 (selected if yes else rejected).append(rec)
 print(b['id'],h,new,'views',len(f),'median',rec['medianSilhouetteFraction'],'pixels',N,'select',yes,flush=True)
rep={'mappedEastFootprints':len(B),'headings':[str(x) for x in heads],'crossSupportedPoints':len(P),'independentOriginalCameraIds':len(cams),'reservedOriginalCameras':int(camHold.sum()),'candidateCount':len(candidates),'selected':selected,'rejected':rejected,'limits':'Height estimates from measured static stereo + actual visible source silhouettes. Original camera ID split shared across headings. Not roof survey or independent image quality; render trial and rejection if artifacts.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print({k:v if not isinstance(v,list) else len(v) for k,v in rep.items()},flush=True)

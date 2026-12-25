"""Validate tentative northern height increases against static architecture
silhouette in independently reserved original TRAIN references. Keep
mapped/height-raster prior if evidence insufficient. All whole holdouts excluded."""
import os,sys,json,cv2,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');os.environ['STEREO_HEADING_DEG']='-90';sys.path.insert(0,str(p))
import dense_longitudinal_city_stereo_460 as st
d=p/'osm-north-461';D=json.load(open(d/'buildings.json'));rows={b['id']:b for b in D['buildings']};meta=json.load(open(p/'dense-north-460/metrics.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'};refs=[]
for k,a in enumerate(meta['referenceViews']):
 if k%4!=1:continue
 q=poses[a['id']];_,_,_,_,mask=st.rectify(Path('capture'),q);mask=cv2.dilate(mask.astype('u1'),np.ones((3,3),'u1'))>0;refs.append((np.asarray(q['cameraLocalM']),mask))
def silhouette(b,C,h):
 R=np.array([[x,y,z] for y in [-3.4,-3.4+h] for x,z in b['ring']]);cam=(R-C)@st.M.T
 if cam[:,2].min()<1:return None
 uv=cam[:,:2]/cam[:,2,None]*st.F+[st.W/2,st.H/2];m=np.zeros((st.H,st.W),'u1');cv2.fillConvexPoly(m,cv2.convexHull(np.rint(uv).astype('i4')),1);return m.astype(bool)
accepted=[];rejected=[]
for q in D['report']['stereoCandidateHeights']:
 b=rows[q['id']];checks=[]
 for k,(C,mask) in enumerate(refs):
  old= silhouette(b,C,q['oldHeightM']);new=silhouette(b,C,q['heightM'])
  if old is None or new is None:continue
  add=new&~old;N=add.sum()
  if N>=12:checks.append({'reservedReference':k,'addedPixels':int(N),'actualBuildingFraction':float((add&mask).sum()/N)})
 f=[c['actualBuildingFraction'] for c in checks];ok=len(f)>=2 and np.median(f)>=.83 and min(f)>=.63 and q['fitPoints']>=55 and q['reservedPoints']>=15
 r={**q,'checks':checks,'accepted':bool(ok)}
 if ok:accepted.append(r);b['heightSource']=b['source']='stereo plus reserved northern silhouette estimate'
 else:rejected.append(r);b['height']=q['oldHeightM'];b['heightSource']=b['source']='prior mapped-level/raster estimate retained'
D['report']['heightSourceCounts']={s:sum(b['heightSource']==s for b in D['buildings']) for s in sorted(set(b['heightSource'] for b in D['buildings']))};D['report']['silhouetteAccepted']=len(accepted);D['report']['silhouetteRejected']=len(rejected)
(d/'buildings-462.json').write_text(json.dumps(D,indent=2));rep={'reservedReferenceCount':len(refs),'accepted':accepted,'rejected':rejected,'limits':'Conservative source silhouette checks, still approximate footprint identity/elevation; no whole-photo holdout tuning.'};(d/'silhouette-462-report.json').write_text(json.dumps(rep,indent=2));print({'accepted':len(accepted),'rejected':len(rejected),'heights':D['report']['heightSourceCounts']})

"""Triangulate repeated rail-post endpoints from three independent native training photos.
No heldout used in fit; manual picks are approximate and uncertainty is reported.
"""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387/rail-profile-554');a={q['label']:q for q in json.load(open(p/'cases-private.json'))}
tracks=[
 {'id':'first-post-right-of-curve','top':{'249.61':[1132,792],'253.18':[833,849],'256.46':[410,923]},'bottom':{'249.61':[1097,831],'253.18':[812,899],'256.46':[433,973]},'widthTopPx':{'249.61':7.,'253.18':9.,'256.46':11.}},
 {'id':'first-post-left-of-curve','top':{'249.61':[1007,790],'253.18':[676,852],'256.46':[241,922]},'bottom':{'249.61':[995,833],'253.18':[696,899],'256.46':[296,966]},'widthTopPx':{'249.61':7.,'253.18':9.,'256.46':12.}}]
def proj(q,P):
 v=(P-np.array(q['C']))@np.array(q['RworldToCamera']).T
 return q['focalPx']*v[:2]/v[2]+q['size']/2-.5
def tri(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for k,pt in obs.items():
  q=a[k+'-train'];r=np.r_[(np.asarray(pt)+.5-q['size']/2)/q['focalPx'],1]@np.array(q['RworldToCamera']);r/=np.linalg.norm(r);N=np.eye(3)-np.outer(r,r);A+=N;b+=N@q['C']
 P=np.linalg.solve(A,b);err=[float(np.linalg.norm(proj(a[k+'-train'],P)-pt)) for k,pt in obs.items()]
 return P,err
rows=[]
for t in tracks:
 top,e0=tri(t['top']);bot,e1=tri(t['bottom']);width=[]
 for k,w in t['widthTopPx'].items():
  q=a[k+'-train'];deriv=np.linalg.norm(proj(q,top+np.array([0,0,.01]))-proj(q,top-np.array([0,0,.01])))/.02;width.append(w/deriv)
 rows.append(dict(id=t['id'],top=top.tolist(),bottom=bot.tolist(),topErrorPx=e0,bottomErrorPx=e1,heightM=float(top[1]-bot[1]),topMinusBottomX=float(top[0]-bot[0]),topMinusBottomZ=float(top[2]-bot[2]),estimatedWidthM=width))
rep={'trainPhotos':3,'postMeasurements':rows,'medianHeightM':float(np.median([r['heightM'] for r in rows])),'medianTopMinusBottomXM':float(np.median([r['topMinusBottomX'] for r in rows])),'medianEstimatedWidthM':float(np.median(np.concatenate([r['estimatedWidthM'] for r in rows]))),'limits':'Two manually tracked repeated posts in one local bend. Profile orientation evidence, not full-route individual survey; widths from projected pixel strips and approximate lateral tangent. Need independent views.'}
(p/'measurement-private.json').write_text(json.dumps(rep,indent=2));public={k:v for k,v in rep.items() if k!='postMeasurements'};public['postMeasurements']=[{k:v for k,v in r.items() if k not in ['top','bottom']} for r in rows];(p/'measurement-public.json').write_text(json.dumps(public,indent=2));print(public)

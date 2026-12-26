"""Fit the actual straight rail top and post foot line from visible source
rectifications. Leave two whole training cameras out of the geometric fit.
No whole-photo independent appearance claim or surveyed public width."""
import numpy as np,json
from pathlib import Path
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';O=J/'signal-rail-source-align-1654';A=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=A['C'];meta=json.load(open(O/'near-camera-targets-private.json'))
obs={
64:{'top':[[20,354],[320,290],[800,187],[1050,138]],'foot':[[99,395],[330,340],[534,299],[782,241],[909,211]]},
65:{'top':[[15,271],[450,263],[800,255],[1050,248]],'foot':[[36,311],[239,311],[437,309],[640,300],[847,293],[1040,287]]},
66:{'top':[[20,197],[550,266],[1050,304]],'foot':[[120,252],[538,298],[734,317],[925,338]]},
67:{'top':[[30,254],[500,300],[1050,355]],'foot':[[183,321],[410,340],[618,354],[832,367],[1035,385]]},
68:{'top':[[300,212],[600,257],[1040,325]],'foot':[[350,280],[392,291],[610,321],[810,347],[1009,369]]}}
def unit(q):return q/np.linalg.norm(q)
def basis(i):
 c=C[i];q=meta[str(i)];f=unit(np.array(q['target'])-c);r=unit(np.cross(f,[0,1,0]));u=np.cross(r,f);return f,r,u,float(q['focal'])
def ray(i,x,y):
 f,r,u,F=basis(i);return unit(f+((x+.5)-540)/F*r+(360-(y+.5))/F*u)
def plane(i,mode):
 X=np.array(obs[i][mode]);D=np.array([ray(i,*q)for q in X]);_,_,v=np.linalg.svd(D);return unit(v[-1])
def project(i,q):
 f,r,u,F=basis(i);d=np.array(q)-C[i];z=d@f;return np.stack([F*(d@r)/z+539.5,359.5-F*(d@u)/z],axis=-1)
def fit(ids,mode):
 n=np.array([plane(i,mode)for i in ids]);_,_,vv=np.linalg.svd(n);d=unit(vv[-1]);d*=1 if d[2]>0 else -1
 center=C[65]+np.array([-2.,-3.,0.]);rhs=np.array([N@(C[i]-center) for N,i in zip(n,ids)])
 q=np.linalg.lstsq(np.vstack([n,d]),np.r_[rhs,0.],rcond=None)[0]+center;return q,d
def err_line(i,q,d,mode):
 screen=project(i,np.stack([q-6*d,q+6*d]));a,b=screen;n=unit(np.array([-(b-a)[1],(b-a)[0]]));return abs((np.array(obs[i][mode])-a)@n)
train=[64,65,67];hold=[66,68];g=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');V=g['V'].reshape(len(g['stations']),len(g['lateral']),3);sta=g['stations'];res={};lines={}
for mode in ['top','foot']:
 q,d=fit(train,mode);q2,d2=fit(list(obs),mode);lines[mode]=(q2,d2);rows=[]
 for i in obs:
  e=err_line(i,q,d,mode);rows.append({'cameraIndex':i,'fit':i in train,'medianPx':float(np.median(e)),'individualPx':e.tolist()})
 res[mode]={'pointXYZAllCameraFit':q2.tolist(),'directionXYZAllCameraFit':d2.tolist(),'separateHoldoutCameraMedianPx':float(np.median(np.concatenate([err_line(i,q,d,mode)for i in hold]))),'rows':rows}
# Intersect horizontal line with local station cross-section. Source
# known upper atlas assumed y, line fits actual top/foot separately.
sections=[]
for st in np.linspace(237,259,45):
 cc=np.array([np.interp(st,sta,V[:,16,i])for i in range(3)]);east=np.array([np.interp(st,sta,V[:,-1,i])for i in range(3)]);u=unit((east-cc)[[0,2]]);row={'stationM':float(st),'sourceChartCenterXYZ':cc.tolist()}
 for mode,(q,d)in lines.items():
  a=np.linalg.lstsq(np.stack([d[[0,2]],-u],axis=1),cc[[0,2]]-q[[0,2]],rcond=None)[0];pt=q+a[0]*d;row[mode+'XYZ']=pt.tolist();row[mode+'LateralM']=float(a[1])
 row['heightM']=row['topXYZ'][1]-row['footXYZ'][1];row['footVsChartGradeM']=row['footXYZ'][1]-cc[1];sections.append(row)
res['sections']=sections;res['evidence']={'fitTrainingCameras':train,'reservedGeometryTrainingCameras':hold,'sourceTrainingImagesNotWholePhotoHoldouts':True,'limits':'Manually picked top/foot bar lines on visible calibrated source photographs. Fit straight segment only. Cross-sections station 237–259 candidate, unsupported continuation outside omitted; exact transition and kiosk boundary require refinement. No certified walk width.','sourceChartOffsetMBefore':8.}
(O/'rail-line-fit-public.json').write_text(json.dumps(res,indent=2));(O/'rail-observations-private.json').write_text(json.dumps(obs,indent=2));print(json.dumps({k:{x:v for x,v in q.items()if x!='rows'}for k,q in res.items()if k in ('top','foot')},indent=2));print('range',[(k,min(z[k]for z in sections),max(z[k]for z in sections))for k in ('topLateralM','footLateralM','heightM','footVsChartGradeM')])

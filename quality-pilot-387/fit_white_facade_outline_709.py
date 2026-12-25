"""Training-source plane intersection for the white adjacent building:
actual upper corner/roof/entry bounds, not inferred from generic height."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387/white-facade-front-707');m=json.load(open(p/'window-axes-708-private.json'));C=np.array(m['centerXZ']);a=np.deg2rad(m['orientationEastDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
# Observed front outer edges at second-floor level, coping shoulder, and
# large central fully glazed opening from native near-normal source.
obs={
 -10:{'left':(618,756),'right':(864,742),'roofLeft':(627,698),'roofRight':(856,673)},
 15:{'left':(595,765),'right':(889,758),'roofLeft':(617,677),'roofRight':(878,668),'entryLeft':(696,873),'entryRight':(774,870),'entryTop':(735,859),'entryBottom':(735,975)},
 40:{'left':(587,775),'right':(879,785),'roofLeft':(595,675),'roofRight':(874,687)},
 60:{'left':(593,762),'right':(854,778),'roofLeft':(599,670),'roofRight':(850,696)}
}
rows=[]
for k,d in obs.items():
 q=M[k];cam=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);K=q['intrinsicsNormalized'];W,H=q['imageSize']
 for lab,(u,v) in d.items():
  D=np.array([(u/W-K[2])/K[0],(v/H-K[3])/K[1],1.])@R;t=((C-cam[[0,2]])@E)/(D[[0,2]]@E);X=cam+t*D;rows.append(dict(camera=k,feature=lab,alongM=float((X[[0,2]]-C)@N),heightM=float(X[1])))
def med(key,field):return float(np.median([q[field] for q in rows if q['feature']==key]))
ext=[med(k,'alongM') for k in ['left','right']];roof=[med(k,'heightM') for k in ['roofLeft','roofRight']];entry=[med(k,'alongM') for k in ['entryLeft','entryRight']]+[med(k,'heightM') for k in ['entryBottom','entryTop']]
rep={'alongRangeM':ext,'widthM':ext[1]-ext[0],'copingHeightsM':roof,'largeGlazedEntryAlongAndHeightM':entry,'rows':rows,'limits':'Training rays on measured top-window plane. Roof coping depth and entry recess not directly measured.'}
(p/'outline-709-private.json').write_text(json.dumps(rep,indent=2));print(rep)

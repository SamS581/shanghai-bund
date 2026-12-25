"""Independent whole-photo landmark projection errors against reserved native
source poses. Fixed manual points on the two withheld images; do not use
these marks to change training geometry."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');d=p/'north-architecture-581-actual'
D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));P=lambda k:np.array(D[k]['worldM'])
old={
 'bankChinaEastRoofSouthCorner':[-77.29,62.8,-191.15],
 'bankChinaEastRoofNorthCorner':[-74.49,62.8,-207.6],
 'bankChinaSouthRoofWestCorner':[-93.94,62.8,-192.37],
 'peaceHotelLanternTop':[-88.02,72.6,-158.13],
 'peaceLanternBaseRoofPeak':[-88.02,69.6,-158.13],
 'peaceEastRoofSouthCorner':[-80.53,53.6,-150.91],
 'peaceEastRoofNorthCorner':[-80.8,53.6,-165.62]}
marks=[
 {'bankChinaEastRoofSouthCorner':[354,245],'bankChinaEastRoofNorthCorner':[455,241],'peaceHotelLanternTop':[214.5,247],'peaceLanternBaseRoofPeak':[214.5,263],'peaceEastRoofSouthCorner':[175,306],'peaceEastRoofNorthCorner':[234,305]},
 {'bankChinaEastRoofSouthCorner':[348,263],'bankChinaEastRoofNorthCorner':[410,282],'bankChinaSouthRoofWestCorner':[308,291],'peaceHotelLanternTop':[219,217],'peaceLanternBaseRoofPeak':[219,234],'peaceEastRoofSouthCorner':[199.5,275],'peaceEastRoofNorthCorner':[249,293]}]
cases=json.load(open(d/'cases-private.json'))['cases'];f=640/(2*np.tan(np.radians(65)/2));rows=[]
for i,(q,obs) in enumerate(zip(cases,marks)):
 C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera'])
 def project(X):
  X=R@(np.array(X)-C);return f*X[:2]/X[2]+[320,320]-.5
 for k,u in obs.items():
  o=project(old[k]);n=project(P(k));rows.append({'case':i,'landmark':k,'oldPx':o.tolist(),'newPx':n.tolist(),'observedPx':u,'oldErrorPx':float(np.linalg.norm(o-u)),'newErrorPx':float(np.linalg.norm(n-u))})
report={'rows':rows,'medianOldPx':float(np.median([r['oldErrorPx'] for r in rows])),'medianMeasuredPx':float(np.median([r['newErrorPx'] for r in rows])),'limits':'Independently reserved whole-photo camera and fixed manual landmark marks. Projected metric geometry only, not actual rendered photorealism. Old Bank eave corresponds to lower edge of previously wrong sloping roof; old Peace points from original mesh. Fitted roof planes subsequently regularize some y by small amount.'}
(d/'geometry-evaluation-private.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2));print([(r['landmark'],round(r['oldErrorPx'],1),round(r['newErrorPx'],1)) for r in rows])

"""Fit actual raised stone podium's visible east facade, using the measured
paired stone pier locations as geometric anchors. Native training evidence only.
Main panel upper/lower edges and inner pier junctions manually observed."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
p=Path('quality-pilot-387');S=p/'customs-south-clock-592';N=p/'customs-north-clock-598';r=json.load(open(S/'podium-fit-631-private.json'))
D={('n',int(q['key'].replace('view-',''))):q for q in json.load(open(N/'manifest.json'))['sources']};D.update({('s',int(q['key'].replace('view-',''))):q for q in json.load(open(S/'manifest.json'))['sources']})
ang=np.deg2rad(r['orientationEastDeg']);E=np.array([np.cos(ang),0,np.sin(ang)]);Nw=np.array([np.sin(ang),0,-np.cos(ang)]);C=np.array([r['axisCenterXZ'][0],0,r['axisCenterXZ'][1]])
# Interior wall corners where center panel meets the real piers: left end 
# in north views is southern end. The close front views are most reliable.
O={('n',55,'s','top'):(552,685.5),('n',55,'s','bot'):(552,725.5),('n',75,'s','top'):(550.5,686.5),('n',75,'s','bot'):(550.5,730.5),('n',90,'s','top'):(553.2,687),('n',90,'n','top'):(648.8,679),('n',90,'n','bot'):(648.8,716.2),('n',100,'s','top'):(557.2,683.4),('n',100,'n','top'):(659.2,683.4),('n',100,'s','bot'):(557.2,722.2),('n',100,'n','bot'):(659.2,722.2),('s',155,'n','top'):(660.4,685),('s',155,'n','bot'):(660.4,716.6),('s',205,'n','top'):(638.4,669.8),('s',205,'n','bot'):(638.4,693)}
def proj(X,q):
 v=np.array(q['rotationWorldToCamera'])@(X-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];return v[:2]/v[2]*[W*fx,H*fy]+[W*cx,H*cy]
def xyz(a,k):
 _,_,end,h=k;e,ns,nn,top,base=a;return C+e*E+(ns if end=='s' else nn)*Nw+[0,top if h=='top' else base,0]
def err(a,keys):
 return np.concatenate([proj(xyz(a,k),D[k[:2]])-np.array(O[k]) for k in keys])
a0=[r['eastOffsetM']-.7,r['southAlongNorthM']+1.0,r['northAlongNorthM']-1.0,r['capTopHeightM']-1.4,r['plinthBaseHeightM']]
bounds=([4,-7,4,38,34],[8,-4,7,42.5,38])
fit=least_squares(lambda a:err(a,list(O)),a0,bounds=bounds,loss='soft_l1',f_scale=2.5,max_nfev=200);a=fit.x;e=np.linalg.norm(err(a,list(O)).reshape(-1,2),axis=1);L=[]
for cam in sorted(set(k[:2] for k in O)):
 tr=[k for k in O if k[:2]!=cam];te=[k for k in O if k[:2]==cam];b=least_squares(lambda x:err(x,tr),a,bounds=bounds,loss='soft_l1',f_scale=2.5,max_nfev=200).x;L.extend(np.linalg.norm(err(b,te).reshape(-1,2),axis=1))
r2={'axisCenterXZ':r['axisCenterXZ'],'orientationEastDeg':r['orientationEastDeg'],'eastOffsetM':float(a[0]),'southInnerM':float(a[1]),'northInnerM':float(a[2]),'topHeightM':float(a[3]),'baseHeightM':float(a[4]),'corners':{f'{end}-{h}':xyz(a,('n',100,end,h)).tolist() for end in ['s','n'] for h in ['top','bot']},'medianFitPx':float(np.median(e)),'medianLeaveOneCameraOutPx':float(np.median(L)),'p90FitPx':float(np.percentile(e,90)),'observations':{'-'.join(map(str,k)):v for k,v in O.items()},'limits':'Manual actual inner pier junction and podium panel edge; front face fit only, side/back extent unobserved, roof/cornice modeled separately.'}
(S/'podium-wall-fit-632-private.json').write_text(json.dumps(r2,indent=2));print(json.dumps({k:v for k,v in r2.items() if k!='observations'},indent=2))

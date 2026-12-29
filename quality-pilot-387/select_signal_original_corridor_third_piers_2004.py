"""Restrict third region to source-consistent lamp axes. Two kiosk-occluded
bases are explicitly inferred from measured shade and median neighboring mast
height; no claim of independently triangulated bases for these two."""
import json,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=json.load(open(R/'original-corridor-third-pier-triangulation-private.json'));D=json.load(open(R/'original-corridor-third-deck-private.json'))
s0,s1=D['stationStart'],D['stationEnd'];rail=np.array(D['rail']);ss=np.linspace(s0,s1,len(rail));ok=[]
for q in P:
 if not ('shade'in q and 'base'in q):continue
 a,b=q['base'],q['shade']
 if not(s0+.5<a['station']<s1-.5 and a['railOffsetM']<1.5 and b['railOffsetM']<1.5 and a['medianPx']<5 and b['medianPx']<5 and max(a['maxPx'],b['maxPx'])<8 and 2.6<q['mastHeightM']<3.2 and q['mastXYDifferenceM']<.35):continue
 q['baseMethod']='multi-view measured';ok.append(q)
assert len(ok)>=4
height=float(np.median([q['mastHeightM'] for q in ok]));inferred=[]
for q in P:
 if 'base'in q or 'shade' not in q:continue
 b=q['shade']
 if not(s0+.5<b['station']<s1-.5 and b['railOffsetM']<1.5 and b['medianPx']<3 and b['maxPx']<5):continue
 a=np.asarray(b['world'])-np.array([0,0,height]);k=int(np.argmin(abs(ss-b['station'])));q['base']=dict(world=a.tolist(),station=b['station'],railOffsetM=b['railOffsetM'],heightAboveRailGround=float(a[2]-rail[k,2]),medianPx=0.,maxPx=0.,rows=[],errors=[],inferred=True)
 q['baseMethod']='inferred vertical axis and median adjacent measured mast height';q['mastHeightM']=height;q['mastXYDifferenceM']=0.;inferred.append(q)
out=sorted(ok+inferred,key=lambda a:a['base']['station'])
(R/'original-corridor-third-pier-selected-private.json').write_text(json.dumps(out,indent=2));print('measured two-landmark axes',len(ok),'inferred bases',len(inferred),'height',height)

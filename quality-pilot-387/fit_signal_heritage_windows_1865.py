"""Project manually identifiable left-wing windows to the measured front cornice plane.
Report actual source-consistent window rhythm and floor heights, not independent 3D triangulation."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-adjacent-heritage-source-1860';O=J/'signal-adjacent-heritage-window-fit-1865';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-adjacent-heritage-fit-1863/heritage-fit-public.json'));P={k:np.array(v)for k,v in fit['pointsXYZ'].items()};cams={q['row']:q for q in json.load(open(A/'heritage-cameras-public.json'))['views']}
a=P['frontLeftCornice'][[0,2]];b=P['frontRightCornice'][[0,2]];L=np.linalg.norm(b-a);t=(b-a)/L;n=np.array([-t[1],t[0]])
def ray(i,xy):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=f+(xy[0]-(q['W']-1)/2)*r/q['F']-(xy[1]-(q['H']-1)/2)*u/q['F'];return C,v
def hit(i,xy):
 C,v=ray(i,xy);lam=(a-C[[0,2]])@n/(v[[0,2]]@n);p=C+lam*v;return [(p[[0,2]]-a)@t,p[1]]
# Measured opening centers for 2 leftmost bays across five floors. Each row manually read from native reprojections.
marks={
 'window0floor0':{59:(316,588),63:(267,602),67:(268,592),73:(308,568)},
 'window1floor0':{59:(350,586),63:(307,602),67:(309,593),73:(334,565)},
 'window0floor1':{59:(315,546),63:(271,554),67:(272,547),73:(306,529)},
 'window1floor1':{59:(350,546),63:(311,553),67:(310,546),73:(334,528)},
 'window0floor2':{59:(315,503),63:(272,504),67:(273,498),73:(306,489)},
 'window1floor2':{59:(350,503),63:(313,503),67:(310,496),73:(334,487)},
 'window0floor3':{59:(315,462),63:(274,457),67:(278,448),73:(310,449)},
 'window1floor3':{59:(350,460),63:(315,456),67:(314,447),73:(338,448)},
 'window0floor4':{59:(317,421),63:(276,409),67:(280,400),73:(357,407)},
 'window1floor4':{59:(352,421),63:(316,409),67:(317,400),73:(385,408)},
 'window2floor4':{59:(402,420),63:(372,414),67:(372,408),73:(410,411)},
 'window3floor4':{59:(437,421),63:(411,414),67:(410,408),73:(431,412)}
}
# 73 front-left tree partly hides first bay, and its highest two visible windows may be next bays.
for name in marks:
 marks[name].pop(73,None) # tree obscures the correct bay; ambiguous observations excluded
results={}
for k,m in marks.items():
 q=np.array([hit(i,xy)for i,xy in m.items()]);med=np.median(q,axis=0);results[k]={'medianAlongAndY':med.tolist(),'sourceSpreadM':np.linalg.norm(q-med,axis=1).tolist(),'perSource':{str(i):v.tolist()for i,v in zip(m,q)}}
(O/'window-rhythm-public.json').write_text(json.dumps({'limits':'Source camera/plane projected window center observations in visible left part; uncertain or occluded marks may need rejection. No complete full-face architecture established.','frontWidthM':L,'points':results},indent=2))
for k,v in results.items():print(k,np.round(v['medianAlongAndY'],3),np.round(v['sourceSpreadM'],2))

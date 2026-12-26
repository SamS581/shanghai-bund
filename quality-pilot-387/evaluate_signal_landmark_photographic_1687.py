"""Compare low-sample actual preview with prior full quality filtered to
same dimensions. Screening only; final selection requires native full
quality same-camera render and translated walking proof.
"""
from PIL import Image
from pathlib import Path
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-landmark-photographic-1687'
rows=[]
for i,box in [(65,(490,0,850,195)),(70,(505,0,890,200)),(62,(455,0,850,200))]:
 p=O/f'source{i}-landmark-textured.png'
 if not p.exists():continue
 t=Image.open(p);W,H=t.size;paths=[J/'signal-west-native-facade-1674'/f'source{i}-west-photo-private.jpg',J/'signal-existing-towers-1684'/f'source{i}-full.png',p]
 a,b,c=[gaussian_filter(np.asarray(Image.open(q).convert('RGB').resize((W,H),Image.Resampling.LANCZOS),np.float32)/255,(.85,.85,0))for q in paths]
 x,y,X,Y=np.rint(np.array(box)*np.array([W/900,H/600,W/900,H/600])).astype(int);m0=float(np.abs(a[y:Y,x:X]-b[y:Y,x:X]).mean());m1=float(np.abs(a[y:Y,x:X]-c[y:Y,x:X]).mean());w0=float(np.abs(a-b).mean());w1=float(np.abs(a-c).mean());rows.append({'cam':i,'candidateReserve':i!=65,'size':[W,H],'landmarkMAE':[m0,m1],'landmarkChangePct':100*(m0-m1)/m0,'wholeMAE':[w0,w1],'wholeChangePct':100*(w0-w1)/w0})
r={'limits':'Actual lower resolution preview compared against downsampled full-quality prior; different sample count. Screening only, not a selection quality metric. Source62/70 did not contribute to current projected textures.','rows':rows};(O/'landmark-screen-public.json').write_text(json.dumps(r,indent=2));print(r)

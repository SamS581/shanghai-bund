"""Actual visual-only candidate evaluation. Prior selected CP835 native
render downsampled to preview (not a full-resolution selection benchmark).
Vessel/dock boxes from actual references. Lower water datum and short rail
candidate are combined, so never attribute whole improvement solely to boat.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import gaussian_filter
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-water-datum-scene-1691';S=J/'signal-water-reflection-1689'
rows=[]
boxes={65:((595,360,900,535),(0,465,595,600)),70:((345,360,900,600),(0,465,345,600)),62:((770,380,900,575),(0,480,760,600))}
for i,(boat,near) in boxes.items():
 f=O/f'source{i}-datum-vessel-preview.png';im=Image.open(f);W,H=im.size;ps=[S/f'source{i}-east-photo-private.jpg',S/f'source{i}-satin-full.png',f];a,b,c=[gaussian_filter(np.asarray(Image.open(p).convert('RGB').resize((W,H),Image.Resampling.LANCZOS),np.float32)/255,(.85,.85,0))for p in ps]
 row={'camera':i,'reserve':i!=65}
 for n,B in [('boatDock',boat),('nearDeck',near),('wholeFrame',(0,0,900,600))]:
  x,y,X,Y=np.rint(np.array(B)*np.array([W/900,H/600,W/900,H/600])).astype(int);m=float(np.abs(a[y:Y,x:X]-b[y:Y,x:X]).mean());t=float(np.abs(a[y:Y,x:X]-c[y:Y,x:X]).mean());row[n]={'box900':B,'priorMAE':m,'candidateMAE':t,'improvementPct':100*(m-t)/m}
 rows.append(row)
r={'rows':rows,'limits':'Actual preview (504x336) compared to downsampled full-quality prior, different sample count. Combined candidate includes provisional 4.88m water lowering, moored scenery and incomplete local 7.77m rail extension. No precise tide, hull identity, dock integrity, ferry travel or navigation claim. Inspect floating/occluded geometry and validate full views before selection.'};(O/'datum-vessel-screen-public.json').write_text(json.dumps(r,indent=2));print(r)

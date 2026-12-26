"""Approximate roof-level fit for Super Brand Mall from 2023 licensed
aerial image and true mapped footprint. Source corners are hand-estimated
on visible gold cornice, not surveyed matching points. Separate x/y
residual, reserve edge check, no claim of exact current height."""
import json,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'superbrand-mall-1575';D.mkdir(exist_ok=True);o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];root=ET.parse(P/'map/journey-corridor.osm').getroot();N={q.get('id'):((float(q.get('lon'))-o['lon'])*o['metersPerDegLon'],(o['lat']-float(q.get('lat')))*o['metersPerDegLat'])for q in root.findall('node')};w=next(q for q in root.findall('way')if q.get('id')=='40779113');a=np.array([N[q.get('ref')]for q in w.findall('nd')])[:-1];f=json.load(open(P/'pearl-ring-aerial-fit-1521/ring-aerial-fit-1521-public.json'));C=np.array(f['cameraCandidateXYZ']);F=np.array(f['cameraForwardCandidate']);r=np.cross(F,[0,1,0]);r/=np.linalg.norm(r);up=np.cross(r,F);roll=f['parameters'][4];r,up=r*np.cos(roll)+up*np.sin(roll),up*np.cos(roll)-r*np.sin(roll);fx=1000*35/35.7*f['parameters'][5];cy=1000/3+f['parameters'][6];base=-3.43
def proj(xz,y):
 a0=np.c_[xz[:,0],np.full(len(xz),y),xz[:,1]]-C;d=a0@F;return np.stack([500+fx*(a0@r)/d,cy-fx*(a0@up)/d],1)
# The near roof edge is OSM corner chain 1-2-3-4. Source image points
# estimated along top cornice at x=705..985. Fit y height by evaluating
# projective line y at fixed image x. It is deliberately not a roof
# corner correspondence assumption.
observed=np.array([[705,72],[730,78],[756,86],[784,93],[812,99],[850,103],[900,103],[950,103],[985,103]],float);train=np.array([1,1,0,1,1,0,1,1,0],bool)
def interp(h):
 b=proj(a[[1,2,3,4]],base+h);return np.interp(observed[:,0],b[:,0],b[:,1])
sol=least_squares(lambda x:(interp(x[0])-observed[:,1])[train],np.array([49.]),bounds=([35.],[60.]),loss='soft_l1',f_scale=2);height=float(sol.x[0]);res=interp(height)-observed[:,1];old=interp(30)-observed[:,1]
rep={'mappedWay':'https://www.openstreetmap.org/way/40779113','knownName':'Super Brand Mall','officialSource':'https://superbrandmall.com/en/about-us','knownAboveGradeFloors':10,'sourceImage':'https://commons.wikimedia.org/wiki/File:明珠环.jpg','sourceCreator':'Lt2818','sourceLicense':'CC BY-SA 4.0','sourceDate':'2023-09-17','assumedGradeY':base,'estimatedCorniceHeightM':height,'trainMedianVerticalPx':float(np.median(abs(res[train]))),'reserveMedianVerticalPx':float(np.median(abs(res[~train]))),'illustrative30mReserveVerticalPx':float(np.median(abs(old[~train]))),'projectedCorniceXz':a.tolist(),'limits':'OSM footprint fixed; approximate archival source camera; manual top-cornice edge picks only, dependent on assumed local grade. Source height is a candidate, not independently measured current roof or full mall geometry. No advertising content or source pixels included in GitHub.'}
(D/'mall-height-1575-public.json').write_text(json.dumps(rep,indent=2));im=Image.open(P/'licensed-reference-1518/pearl_ring_aerial_2023.jpg').convert('RGB').resize((1000,667));d=ImageDraw.Draw(im);p=proj(a[[1,2,3,4]],base+height);d.line([tuple(q)for q in p],fill='#64ff9c',width=3)
for k,(x,y) in enumerate(observed):
 d.ellipse((x-3,y-3,x+3,y+3),outline='#f6d660'if train[k]else '#f870bb',width=2)
d.rectangle((0,0,1000,24),fill='#18232b');d.text((10,6),f'Fitted cornice height {height:.2f}m | reserved vertical residual {rep["reserveMedianVerticalPx"]:.2f}px (same archival image)',fill='white');im.save(D/'mall-height-proof-private.jpg',quality=93);print(rep,flush=True)

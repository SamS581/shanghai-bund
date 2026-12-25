"""Encode actual photo mask and authored-scene source visibility separately.
Identity and metric range gate prevent projecting unrelated architecture.
Visibility does not prove the authored mesh is correct."""
import numpy as np,json,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/customs-hsbc-day-603');m=json.load(open(p/'manifest.json'));rows=[]
for s in m['sources']:
 q=np.load(p/(s['key']+'-visibility.npz'));D=q['distance'];I=q['objectId'];H,W=D.shape
 d=np.uint16(np.rint(np.clip(D/3500,0,1)*65535));zero=np.zeros_like(d,'u1');enc=np.stack([np.uint8(d>>8),np.uint8(d&255),zero],-1);idenc=np.stack([np.uint8(I>>8),np.uint8(I&255),zero],-1)
 fn=p/(s['key']+'-depth.png');fi=p/(s['key']+'-id.png');Image.fromarray(enc).save(fn);Image.fromarray(idenc).save(fi)
 a=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((W,H),Image.Resampling.BILINEAR));eligible=a[...,3]>192;support=eligible&(I>0)&(D<3500);n=int(support.sum());s.update(visibilityTexture=str(fn),idTexture=str(fi),visibilityResolution=[W,H],actualSourceAlphaAndModeledVisibilityPixels=n)
 rows.append(dict(key=s['key'],actualPhotoPixels=int(eligible.sum()),supportedByAuthoredVisibility=n,coverage=float(n/max(1,eligible.sum())),IDs=np.unique(I[support]).tolist()))
(mpath:=p/'manifest.json').write_text(json.dumps(m,indent=2));(p/'visibility-evaluation-public.json').write_text(json.dumps({'sources':rows,'limits':'Physical mesh visibility plus real source mask. Low coverage indicates existing geometry misalignment or source mask mismatch; no measured geometry claim.'},indent=2));print(rows)

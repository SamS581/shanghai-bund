from pathlib import Path
import numpy as np,json
from PIL import Image
p=Path('quality-pilot-387/customs-cc0-night-1165/architecture-1176');m=json.load(open(p/'manifest.json'));q=np.load(p/'visibility-1177-private.npz');D=q['distance'];I=q['objectId'];G=q['group'];H,W=D.shape
depth=np.uint16(np.rint(np.clip(D/3500,0,1)*65535));zero=np.zeros_like(depth,'u1');fn=p/'visibility-depth-1177.png';Image.fromarray(np.stack([np.uint8(depth>>8),np.uint8(depth&255),zero],-1)).save(fn);rows=[]
for j,s in enumerate(m['sources'],1):
 ids=np.where(G==j,I,0).astype('u2');fi=p/f"{s['key']}-id-1177.png";Image.fromarray(np.stack([np.uint8(ids>>8),np.uint8(ids&255),zero],-1)).save(fi)
 a=np.array(Image.open(s['sourceFile']).convert('RGBA').resize((W,H),Image.Resampling.BILINEAR));eligible=a[...,3]>192;good=eligible&(ids>0)&(D<3500);s.update(visibilityTexture=str(fn),idTexture=str(fi),visibilityResolution=[W,H],actualSourceAlphaAndModeledVisibilityPixels=int(good.sum()));rows.append({'key':s['key'],'sourceMaskPixels':int(eligible.sum()),'supportedPixels':int(good.sum()),'coverage':float(good.sum()/max(1,eligible.sum()))})
(p/'manifest.json').write_text(json.dumps(m,indent=2));(p/'visibility-1177-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual source mask intersected with authored physical depth and object identity, not measured real-world surface support. Test all source regions and translated views.'},indent=2));print(rows)

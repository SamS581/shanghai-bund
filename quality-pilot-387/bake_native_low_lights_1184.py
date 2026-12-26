"""Bake soft fixed world-plane luminous radiance masks only where direct
native route TRAIN views repeatedly agree on bright color. Adjacent
corroborated cells share smooth illumination; unsupported remains alpha0."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-native-low-lights-1183';out=d/'atlas-1184';out.mkdir(exist_ok=True)
D=json.load(open(d/'native-low-lights-1183-private.json'));groups={}
for q in D['cells']:groups.setdefault(str(q['faceKey']),[]).append(q)
rows=[];cellsize=D['cellsizeM'];res=16
for k,qs in groups.items():
 f=D['faces'][k];nu=f['nu'];nv=f['nv'];grid=np.zeros((nv,nu,4),np.float32);used=0
 for q in qs:
  i=q['cellU'];j=nv-1-q['cellV'];c=np.array(q['medianBrightColorRGB']);a=min(.92,max(.30,.4+.52*q['meanBrightRatio']+.04*(q['brightViews']-3)))
  # weaker isolated cells still represented with their confidence but no
  # extrapolated lighting outside qualification.
  grid[j,i,:3]=c;grid[j,i,3]=a;used+=1
 # Soft interpolation inside observed support only. Color premultiplied
 # before filtering to avoid dark fringes, alpha never grows elsewhere.
 g=cv2.resize(grid,(nu*res,nv*res),interpolation=cv2.INTER_NEAREST);support=g[:,:,3]>0
 a=cv2.GaussianBlur(g[:,:,3],(0,0),2.2);c=cv2.GaussianBlur(g[:,:,:3]*g[:,:,3,None],(0,0),2.2)/np.maximum(a[:,:,None],1e-6)
 alpha=np.where(support,a,0.);rgba=np.dstack([c,alpha]);rgba=np.uint8(np.clip(rgba,0,1)*255+.5)
 # Texture coordinates account for clipped last cell (width and height
 # may be smaller than nu/nv*cellsize).
 W=max(4,int(round(f['widthM']/cellsize*res)));H=max(4,int(round((f['y1']-f['y0'])/cellsize*res)));rgba=rgba[-H:,:W]
 name=f'face-{k}-light-1184.png';Image.fromarray(rgba).save(out/name)
 rows.append({'faceKey':int(k),'objectId':f['objectId'],'object':f['object'],'face':f['face'],'texture':name,'cells':used,'faceWidthM':f['widthM'],'faceHeightM':f['y1']-f['y0'],'alphaPixels':int((rgba[:,:,3]>20).sum())})
rep={'faces':len(rows),'qualifiedCells':sum(q['cells'] for q in rows),'nonzeroAlphaTexels':sum(q['alphaPixels'] for q in rows),'rows':rows,'limits':'Only multi-view observed bright source cells on authored fixed low-bank faces; 1.6 m cell scale and alpha confidence, no reconstructed fine window opening geometry. No extrapolation of unsupported adjacent cells.'}
(out/'report-1184-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps({k:v for k,v in rep.items() if k!='rows'},indent=2))

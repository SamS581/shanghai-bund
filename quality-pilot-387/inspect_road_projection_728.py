"""Compare existing mapped roadway to actual calibrated native street crops.
Project near/far edges and centerline from metric 720 mesh. This overlay is
diagnostic only, not an actual rendered scene or a measured road correction."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387/central-road-718');d=Path('quality-pilot-387/central-road-728');d.mkdir(exist_ok=True);M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};mp=json.load(open('quality-pilot-387/central-road-715/existing-road-720-private.json'))
V=np.concatenate([np.array(q['vertsWorldM']) for q in mp['roadFaces']]);Z=np.arange(-40,151,1.0);lines=[]
for z in Z:
 # exact triangle cross-section by intersecting polygon edges at the station.
 xs=[];ys=[]
 for q in mp['roadFaces']:
  v=np.array(q['vertsWorldM'])
  for a,b in zip(v,np.roll(v,-1,axis=0)):
   if min(a[2],b[2])<=z<=max(a[2],b[2]) and abs(b[2]-a[2])>.0001:
    t=(z-a[2])/(b[2]-a[2]);w=a+(b-a)*t;xs.append(w[0]);ys.append(w[1])
 if xs:lines.append([z,min(xs),max(xs),float(np.median(ys))])
L=np.array(lines)
(d/'mapped-cross-sections-728-private.json').write_text(json.dumps(L.tolist(),indent=2))
def proj(P,k):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];uv=(v[...,:2]/np.maximum(v[...,2:],1e-6)*K[:2]+K[2:])*np.array(q['imageSize']);return uv,v[...,2]
for k in [15,40,60,80,100,120]:
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');dr=ImageDraw.Draw(im)
 for col,xx in [('cyan',L[:,1]),('yellow',L[:,2]),('magenta',(L[:,1]+L[:,2])/2)]:
  P=np.stack([xx,L[:,3],L[:,0]],-1);uv,dep=proj(P,k)
  for a,b,da,db in zip(uv[:-1],uv[1:],dep[:-1],dep[1:]):
   if min(da,db)>2 and np.linalg.norm(a-b)<250:dr.line([tuple(a),tuple(b)],fill=col,width=3)
 # Mark every 10m along road center for association.
 P=np.stack([(L[:,1]+L[:,2])/2,L[:,3],L[:,0]],-1);uv,dep=proj(P,k)
 for i,u in enumerate(uv):
  if dep[i]>3 and int(L[i,0])%10==0 and 0<u[0]<1440 and 0<u[1]<1440:dr.text(tuple(u),f'{int(L[i,0])}',fill='white')
 dr.text((10,550),'CYAN far edge | YELLOW near edge | MAGENTA center',fill='white')
 im.crop((0,550,1440,900)).save(d/f'view-{k}-road-overlay-private.jpg',quality=95)

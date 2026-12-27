"""Independent direct appearance reprojection test (not a rendered physical scene)."""
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-shaft-atlas-1786';B=J/'signal-guangming-native-shaft-1798';D=J/'signal-south-guangming-1768';O=J/'signal-guangming-native-render-1799';O.mkdir(exist_ok=True);old=json.load(open(A/'shaft-atlas-public.json'))['walls'];new=json.load(open(B/'native-shaft-public.json'))['faces'];cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};res=[62,69,70];out={'limits':'Fixed same-pixel intersection of held-out camera rays with exact same measured surfaces, comparing old and direct-native RGB atlas before physical lighting. Only texels supported in both; not an actual Blender render or final texture selection.','rows':[]}
for i in res:
 q=cams[i];ref=np.asarray(Image.open(D/f'source{i}-guangming-private.jpg'),float)/255;H,W=ref.shape[:2];a,b=np.meshgrid(np.arange(420,690),np.arange(290,590));c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);ray=f+(a[...,None]-(W-1)/2)*r/q['F']-(b[...,None]-(H-1)/2)*u/q['F'];ray/=np.linalg.norm(ray,axis=-1)[...,None];chosen=np.full(a.shape,np.inf);out0=np.zeros((*a.shape,4));out1=np.zeros_like(out0)
 for j,k in zip(old,new):
  p=np.array(j['quadXYZ']);x=p[1]-p[0];y=p[3]-p[0];n=np.cross(x,y);n/=np.linalg.norm(n);den=ray@n;distance=(p[0]-c)@n/np.where(abs(den)>1e-6,den,1e-6);v=c+ray*distance[...,None]-p[0];ux=(v@x)/(x@x);uy=(v@y)/(y@y);ok=(distance>0)&(distance<chosen)&(ux>=0)&(ux<=1)&(uy>=0)&(uy<=1)
  if not ok.any():continue
  for rec,root,dst in [(j,A,out0),(k,B,out1)]:
   im=np.asarray(Image.open(root/rec['texturePrivateFile']),float)/255;hh,ww=im.shape[:2];xx=ux*ww-.5;yy=(1-uy)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,kk],(yy,xx),order=1,mode='constant',cval=0)for kk in range(4)],-1);dst[ok]=rgb[ok]
  chosen[ok]=distance[ok]
 v=ref[290:590,420:690];mask=(out0[:,:,3]>.65)&(out1[:,:,3]>.65);row={'reserve':i,'commonSupportedPixels':int(mask.sum())}
 for key,z in [('old',out0),('directNative',out1)]:
  er=np.abs(z[:,:,:3]-v);row[key+'MAE']=float(er[mask].mean())if mask.any()else None
  # Edge contrast of source-backed colors on paired-valid adjacent pixels only.
  edge=np.abs(np.diff(z[:,:,:3],axis=1)).mean(2);truth=np.abs(np.diff(v,axis=1)).mean(2);m=mask[:,1:]&mask[:,:-1];row[key+'EdgeError']=float(np.mean(abs(edge[m]-truth[m])))if m.any()else None
 out['rows'].append(row)
(O/'native-direct-reprojection-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

"""Training-only observed color on two curved visual canopy surfaces. Shape
association is approximate and no construction/boarding/navigation system is
represented. Source photos and texture derivatives stay private."""
import numpy as np,json,warnings
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'southern-canopy-wide-source-camera-private.json'))};m={int(k):v for k,v in json.load(open(R/'south-dock-canopy-wide-roof-polygons-private.json')).items()};a=json.load(open(R/'southern-canopy-wide-arch-fit-private.json'))['results'][0];b=json.load(open(R/'southern-canopy-wide-visual-fit-private.json'))['results'][1];
# Preserve the better-fit B rectangular footprint, but use an arch across its
# visually plausible shorter span rather than the long axis. This is a new
# visual hypothesis and requires actual reserved renders.
p=b['params'].copy();p[3],p[4]=p[4],p[3];p[5]+=np.pi/2;b['params']=p;b['limits']+=' Rotated arch axis over fitted plan, independently render.'
rows=[a,b];N,H=512,300;out=[]
for q in rows:
 name=q['name'];x,z,y,ln,wd,angle,rise=q['params'];f=np.array([np.cos(angle),np.sin(angle)]);u=np.array([-f[1],f[0]]);X,Y=np.meshgrid((np.arange(N)+.5)/N*ln-ln/2,(np.arange(H)+.5)/H*wd-wd/2);xy=np.array([x,z])+X[...,None]*f+Y[...,None]*u;Z=y+rise*np.maximum(0,1-(Y/(wd/2))**2)**.8;P=np.stack([xy[...,0],Z,xy[...,1]],-1);images=[]
 for i in (78,80,82,87):
  c=cs[i];assert c['part']=='training';im=Image.open(R/f'southern-canopy-wide-source-training{i}-private.jpg').convert('RGB');A=np.asarray(im).astype(np.float32)/255;M=Image.new('L',im.size);d=ImageDraw.Draw(M);d.polygon([tuple(v)for v in m[i][name]],fill=255);mask=np.asarray(M).astype(float)/255;v=(P-C[i])@np.array(c['cameraFrame']).T;uv=np.array(c['principal'])+c['focalPx']*v[...,:2]/v[...,2,None];p=np.stack([map_coordinates(A[:,:,k],[uv[...,1],uv[...,0]],order=1,mode='nearest')for k in range(3)],-1);covered=map_coordinates(mask,[uv[...,1],uv[...,0]],order=0,mode='constant',cval=0)>0;valid=covered&(v[...,2]>1)&(p[...,2]-p[...,0]>.04)&(p[...,2]>.37)&(p[...,0]<.75);images.append(np.where(valid[...,None],p,np.nan))
 A=np.stack(images);count=np.isfinite(A[...,0]).sum(0)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);de=np.sqrt(np.nanmean((A-med)**2,-1));good=(count>=3)&(np.sum(np.isfinite(de)&(de<.08),axis=0)>=3)
 col=np.asarray(q['color']);tex=np.broadcast_to(col,(H,N,3)).copy();tex[good]=med[good];file=f'southern-canopy-{name}-observed-roof-private.png';maskfile=f'southern-canopy-{name}-observed-mask-private.png';Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/file);Image.fromarray(np.uint8(good)*255).save(R/maskfile);r=dict(**q,texture=dict(file=file,maskFile=maskfile,corroboratedTexels=int(good.sum()),totalTexels=N*H));out.append(r);print(name,q['reserveMedianPx'],r['texture'],flush=True)
(R/'southern-canopy-textured-private.json').write_text(json.dumps(out,indent=2))

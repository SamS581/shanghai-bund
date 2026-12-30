"""Frozen source static foliage probe pixels near measured luminous centers;
no source texture or rendering. Native overlap audit required before light."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import minimum_filter,gaussian_filter
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
L=json.load((P/'west-no14-street-lamps-frozen-private.json').open());lamps=np.array([q['point']for q in L['lamps']]);C={q['row']:q for q in json.load((P/'west-no14-heritage-holdout-cameras-private.json').open())};Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
out=[]
for row in [85,92,95]:
 c=C[row];p=poses[row];W,H=c['size'];F=c['focal'];pr=np.array(c['principal']);A=np.array(c['nativeFrame']);O=B@np.array(c['cameraLocalM']);rgb=np.asarray(Image.open(P/f'west-no14-heritage-{row}-holdout-private.jpg').convert('RGB'),float)/255;lum=rgb.mean(-1);dy,dx=np.gradient(gaussian_filter(lum,.7));grad=np.hypot(dx,dy)
 x,y=np.meshgrid(np.arange(0,W,3),np.arange(0,H,3));r=np.stack([(x+.5-pr[0])/F,(y+.5-pr[1])/F,np.ones_like(x)],-1)@A;r=r.reshape(-1,3);r/=np.linalg.norm(r,axis=1)[:,None];l=r@B@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[:,0],l[:,2]);e=np.arcsin(np.clip(l[:,1],-1,1));sem=np.asarray(Image.open(io.BytesIO(Z.read(f'holdout/{p["id"]}-labels.png'))));lh,lw=sem.shape;Y=np.clip(((.5-e/np.pi)*lh).astype(int),0,lh-1);X=(((theta/(2*np.pi)+.5)%1)*lw).astype(int);veg=minimum_filter((sem==8).astype(np.uint8),size=3)[Y,X]>0
 x=x.ravel();y=y.ravel();col=rgb[y,x];clean=(grad[y,x]<.018)&(col.max(1)<.86)&(col.mean(1)>.055);uv=[]
 for lp in lamps:
  z=(lp-O)@A.T;uv.append(pr+F*z[:2]/z[2])
 masks=[]
 for u,v in uv:masks.append(veg&clean&(abs(x-u)<50)&(y>v+15)&(y<v+125))
 mask=masks[0]|masks[1];ii=np.flatnonzero(mask);rng=np.random.default_rng(1346+row);sel=np.sort(rng.choice(ii,min(120,len(ii)),replace=False));out.append(dict(row=row,pixels=[[int(x[i]),int(y[i])]for i in sel],totalCleanFoliagePixels=int(mask.sum()),limits='Source-only eroded static foliage near observed luminous centers, exact same camera, sample seed fixed.'))
 # Source/actual view preview marks same source pixels at native actual resolution.
 if row==85:
  a=Image.open(P/f'west-no14-heritage-{row}-holdout-private.jpg').convert('RGB').resize((840,600),Image.Resampling.LANCZOS);b=Image.open(P/'no14-prior-q85-actual-private.png').convert('RGB')
  sheet=Image.new('RGB',(1680,600));sheet.paste(a,(0,0));sheet.paste(b,(840,0));from PIL import ImageDraw
  d=ImageDraw.Draw(sheet)
  for i in sel:
   xx=x[i]*.6;yy=y[i]*.6
   for off in (0,840):d.ellipse((xx+off-2,yy-2,xx+off+2,yy+2),outline='cyan',width=1)
  sheet.save(P/'west-lamp-source-native-foliage-overlap-preview-private.jpg',quality=94)
(P/'west-lamp-native-foliage-probes-frozen-private.json').write_text(json.dumps(dict(views=out,gate={'minimumNativeVegetationFraction':.45,'minViews':2},limits='Predeclared minimum actual native vegetation support on at least two held source views; light-only not qualified if intended foliage absent.'),indent=2));print([(r['row'],r['totalCleanFoliagePixels'],len(r['pixels']))for r in out])

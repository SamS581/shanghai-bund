"""Held source silhouette test of frozen measured vegetation voxels only.
No opaque crown hull or inferred trunk. Independent actual held labels."""
import json,hashlib,io,zipfile,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import maximum_filter
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
f=P/'west-tree-A1-expanded-clusters-private.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='22ea8a3a4c96ef3a83ae60bbfee2d9a8371e09b9b1a6395cd4455a103de30d66';D=json.load(f.open());D['clusters']=D['clusters'][:1];D['clusters'][0]['id']='A1-expanded';D['heldGate']=json.load((P/'west-street-tree-clusters-frozen-private.json').open())['heldGate']
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=json.load((P/'west-no14-heritage-holdout-cameras-private.json').open());out=[]
for cl in D['clusters']:
 Q=np.asarray(cl['voxelCenters']);rows=[]
 for c in C:
  row=c['row'];p=poses[row];assert p['role']=='holdout';W,H=c['size'];F=c['focal'];pr=np.array(c['principal']);A=np.array(c['nativeFrame']);O=B@np.array(c['cameraLocalM'])
  v=(Q-O)@A.T;uv=pr+F*v[:,:2]/v[:,2:] 
  mask=Image.new('L',(W,H));d=ImageDraw.Draw(mask)
  for (x,y),z in zip(uv,v[:,2]):
   if z<=0:continue
   rad=F*.28/z
   d.ellipse((x-rad,y-rad,x+rad,y+rad),fill=255)
  m=np.asarray(mask)>0;Y,X=np.where(m);ray=np.stack([(X+.5-pr[0])/F,(Y+.5-pr[1])/F,np.ones_like(X)],-1)@A;ray/=np.linalg.norm(ray,axis=1)[:,None];l=ray@B@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[:,0],l[:,2]);e=np.arcsin(np.clip(l[:,1],-1,1));sem=np.asarray(Image.open(io.BytesIO(Z.read(f'holdout/{p["id"]}-labels.png'))));lh,lw=sem.shape;sy=np.clip(((.5-e/np.pi)*lh).astype(int),0,lh-1);sx=(((theta/(2*np.pi)+.5)%1)*lw).astype(int)
  vmask=maximum_filter((sem==8).astype(np.uint8),size=3)>0;good=vmask[sy,sx];sky=sem[sy,sx]==10
  rec=dict(row=row,projectedArea=int(m.sum()),vegetationPrecision=float(good.mean())if len(good)else 0,skyIntrusion=float(sky.mean())if len(sky)else 1);rows.append(rec);print(cl['id'],rec)
  orig=Image.open(P/f'west-no14-heritage-{row}-holdout-private.jpg').convert('RGB');rgb=np.array(orig);rgb[m]=np.uint8(.6*rgb[m]+.4*np.array([80,220,110]));Image.fromarray(rgb).resize((700,500)).save(P/f'west-tree-{cl["id"]}-held-{row}-overlay-private.jpg',quality=95)
 G=D['heldGate'];passed=sum(r['projectedArea']>=G['minimumProjectedAreaPxPerView']and r['vegetationPrecision']>=G['minimumProjectedVegetationPrecision']and r['skyIntrusion']<=G['maximumSkyIntrusion']for r in rows)>=G['minimumViews']
 out.append(dict(id=cl['id'],views=rows,passHeldSilhouette=bool(passed),limits='Measured sparse occupied voxel projection, not full tree silhouette nor canopy shape. Native no-duplicate and trunk/base separately necessary.'))
(P/'west-tree-A1-expanded-held-validation-private.json').write_text(json.dumps(out,indent=2));print([(x['id'],x['passHeldSilhouette'])for x in out])

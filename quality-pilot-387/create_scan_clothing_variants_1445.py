"""Create neutral clothing-only color alternatives from selected licensed
scan diffuse maps. UV rasterization from bounded upper/lower garment
geometry and cool/green fabric hue mask; preserve actual texture grain,
skin, face, hair, shoes and other colors as far as conservative mask
allows. No source identity alterations or real Bund person photos.
Actual isolated and scene visual inspection required.
"""
import json,numpy as np,cv2,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/assets/hsrd-1438');D=json.load(open(p/'acquisition-1441-public.json'));X={q['poseId']:q for q in json.load(open(p/'wardrobe-orientation-1444-public.json'))['rows']};o=p/'clothing-1445';o.mkdir(exist_ok=True);cv2.setNumThreads(1);rows=[]
# Select activity-diverse poses with conspicuous cool fabric regions.
selected=['HSR0015-Body-035','HSR0023-Body-029','HSR0027-Body-004','HSR0027-Body-029','HSR0028-Body-055','HSR0028-Body-058','HSR0040-Body-004','HSR0040-Body-031','HSR0042-Body-008','HSR0042-Body-010','HSR0081-Body-020','HSR0102-Body-022','HSR0102-Body-043']
for q in D['assets']:
 id=q['poseId'];lod=q['lod']
 if id not in selected or lod!='lod2':continue
 d=p/'mesh-1441'/q['path'];V=[];UV=[];F=[];J=[]
 for l in (d/'mesh.obj').open():
  if l.startswith('v '):V.append([float(v) for v in l.split()[1:4]])
  elif l.startswith('vt '):UV.append([float(v) for v in l.split()[1:3]])
  elif l.startswith('f '):
   t=[x.split('/') for x in l.split()[1:]];ii=[int(x[0])-1 for x in t];jj=[int(x[1])-1 for x in t]
   for k in range(1,len(ii)-1):F.append([ii[0],ii[k],ii[k+1]]);J.append([jj[0],jj[k],jj[k+1]])
 V=np.asarray(V,'f4');UV=np.asarray(UV,'f4');F=np.asarray(F);J=np.asarray(J);mn=V.min(0);mx=V.max(0);height=mx[2]-mn[2];C=(mn+mx)*.5;C[2]=mn[2];V-=C;P=V[F];im=np.asarray(Image.open(d/'diffuse.jpg').convert('RGB')).copy();h,w=im.shape[:2];mask=np.zeros((h,w),'u1');regions={}
 for name,lo,hi in [('upper',.54,.78),('lower',.17,.50)]:
  if X[id]['clothingRegionClasses'].get(name,{}).get('class') not in ('cool blue/cyan','muted green','muted purple'):continue
  # All triangle vertices must be inside conservative central garment
  # geometry. Avoid arm ends and the source neck/face entirely.
  ok=((P[:,:,2]/height>lo)&(P[:,:,2]/height<hi)&(abs(P[:,:,0])<.28)&(abs(P[:,:,1])<.28)).all(1);U=UV[J[ok]];good=(np.ptp(U,axis=1).max(1)<.5)&((U>=0)&(U<=1)).all((1,2));U=U[good];M=np.zeros_like(mask)
  for a in U:
   poly=np.rint(a*[w-1,-(h-1)]+[0,h-1]).astype('i4');cv2.fillConvexPoly(M,poly,255)
  mask=np.maximum(mask,M);regions[name]=int(M.sum()/255)
 if not regions:continue
 # Stream hue and luminance calculations in 128-row blocks, keeping
 # working memory bounded while other render jobs are active.
 soft0=np.zeros((h,w),'u1')
 for y in range(0,h,128):
  sl=slice(y,min(y+128,h));rgb=im[sl].astype('f4')/255;r,g,b=np.moveaxis(rgb,-1,0);lum=.2126*r+.7152*g+.0722*b;chroma=rgb.max(2)-rgb.min(2);fabric=((np.maximum(g,b)-r)>.020)&(chroma>.060)&(lum>.08)&(lum<.90);soft0[sl]=np.uint8((mask[sl]>0)&fabric)*255
 soft0=cv2.GaussianBlur(soft0,(0,0),max(1.2,w/1800));new=np.empty_like(im)
 for y in range(0,h,128):
  sl=slice(y,min(y+128,h));rgb=im[sl].astype('f4')/255;r,g,b=np.moveaxis(rgb,-1,0);lum=.2126*r+.7152*g+.0722*b;soft=soft0[sl].astype('f4')[...,None]*(.92/255);neutral=np.clip((lum*.79+.018)[...,None]*np.array([1.02,1.,.985],'f4'),0,1);new[sl]=np.uint8(np.clip((rgb*(1-soft)+neutral*soft)*255+.5,0,255))
 frac=float((soft0>42).mean())
 if frac<.002:continue
 name=f'{id}-{lod.upper()}-neutral.jpg';Image.fromarray(new).save(o/name,quality=94,subsampling=0);Image.fromarray(soft0).save(o/(name.replace('.jpg','-mask.png')))
 rows.append({'poseId':id,'lod':lod,'sourceTextureSHA256':q['textureSHA256'],'derivedTextureSHA256':hashlib.file_digest((o/name).open('rb'),'sha256').hexdigest(),'textureFile':name,'maskedTexturePixelFraction':frac,'regionUVPixelCount':regions,'limits':'Bounded clothing UV + actual source cool fabric mask; actual 3D visual check before scene selection.'});print(id,lod,frac,flush=True)
rep={'sourcePage':D['sourcePage'],'license':D['license'],'credit':D['credit'],'sourceDerivedClothingVariants':len(rows),'rows':rows,'limits':'Actual scanned texture derivatives, restricted to conservative central garment geometry and cool fabric chroma. Source details retained, no claimed actual clothing colors/identities. Visual review required.'};(o/'clothing-1445-public.json').write_text(json.dumps(rep,indent=2));print('validated texture outputs',len(rows),flush=True)

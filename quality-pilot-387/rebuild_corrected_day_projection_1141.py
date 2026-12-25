"""Full corrected source visibility for six public pedestrian DAY images.

Do not reuse any previous camera's depth/ID maps. Rasterize fixed modeled
north-context triangles at native source resolution in new 1140 cameras.
Retain prior conservative source-only far-bank alpha (manual ROI/lamps/
color), erode edge, then add model identity and robust same-surface
cross-view color consistency. No colors from held-out views enter training.
This is modeled visibility, not measured depth or universal occlusion.
"""
import json,struct,subprocess,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387');root=p/'north-context-1016';src=root/'active-day-1104';d=root/'joint-bank-1091';out=src/'corrected-day-1141';out.mkdir(exist_ok=True)
G=json.load(open(root/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));I=json.load(open(d/'actual-pass-indices-1100-private.json'));poses=json.load(open(p/'day-train-pose-1140/source-poses-1140-private.json'));assert len(poses)==6 and all(q['qualifiedCandidate'] for q in poses.values())
ids=np.asarray([I.get(q['object'],0) for q in G],dtype='i4');assert ids.min()>0 and ids.max()<65536
tri=[]
for i,o in enumerate(G):
 q=C.get(str(i),o);v=np.asarray(q['V'],'f4')
 for f in q['F']:
  for j in range(1,len(f)-1):tri.append((v[f[0]],v[f[j]],v[f[j+1]],i))
views=[]
for k in range(6):
 q=poses[str(k)];rgb=np.asarray(Image.open(src/f'north-day-{k}.png-private.bin').convert('RGBA')).copy();H,W=rgb.shape[:2];K=np.asarray(q['Knormalized'])*[W,H,W,H]
 R=np.asarray(q['R'],'f4');cam=np.asarray(q['C'],'f4');assert abs(np.linalg.det(R)-1)<.003
 views.append(dict(k=k,R=R,C=cam,K=K,W=W,H=H,rgb=rgb,alpha=rgb[...,3],group=k//3))
ip=out/'raster-1141.in';op=out/'raster-1141.out'
with ip.open('wb') as f:
 f.write(struct.pack('ii',len(tri),len(views)))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in views:f.write(q['C'].tobytes()+q['R'].tobytes()+struct.pack('iiffff',q['W'],q['H'],*q['K']))
subprocess.run(['/tmp/raster-calibrated-1107',str(ip),str(op)],check=True)
with op.open('rb') as f:
 for q in views:
  W,H=q['W'],q['H'];j=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W).copy();z=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W).copy();fx,fy,cx,cy=q['K'];valid=(j>=0)&(z<1e10)
  q['j']=j;q['z']=z;q['eligible']=binary_erosion(q['alpha']>127,iterations=1)&valid
  yy,xx=np.mgrid[:H,:W];factor=np.sqrt(1+((xx+.5-cx)/fx)**2+((yy+.5-cy)/fy)**2);q['dist']=np.where(valid,z*factor,0).astype('f4');q['pass']=np.where(valid,ids[np.maximum(j,0)],0)
 assert not f.read(1)
# One 3D model intersection per candidate source pixel. Exact target ID,
# source ray depth agreement and robust appearance in the other views.
rows=[];palette={};manifest=[];proof=Image.new('RGB',(3*512,6*410),'#222');dr=ImageDraw.Draw(proof)
for q in views:
 k=q['k'];W,H=q['W'],q['H'];fx,fy,cx,cy=q['K'];y,x=np.where(q['eligible']);z=q['z'][y,x];P=np.stack([(x+.5-cx)/fx*z,(y+.5-cy)/fy*z,z],axis=-1)@q['R']+q['C'];ident=q['j'][y,x];ref=q['rgb'][y,x,:3].astype('f4')/255;support=np.zeros(len(x),'i2');cross=np.zeros(len(x),'i2');errsum=np.zeros(len(x),'f4')
 for t in views:
  if q is t:continue
  v=(P-t['C'])@t['R'].T;z2=v[:,2];f2,g2,c2,d2=t['K'];u=np.floor(f2*v[:,0]/np.maximum(z2,1e-6)+c2).astype('i4');w=np.floor(g2*v[:,1]/np.maximum(z2,1e-6)+d2).astype('i4');inside=(z2>2)&(u>=0)&(u<t['W'])&(w>=0)&(w<t['H']);u=np.clip(u,0,t['W']-1);w=np.clip(w,0,t['H']-1)
  match=inside&t['eligible'][w,u]&(t['j'][w,u]==ident)&(np.abs(t['z'][w,u]-z2)<np.maximum(3.0,.008*z2))
  e=np.abs(t['rgb'][w,u,:3].astype('f4')/255-ref).mean(1);ok=match&(e<.125)
  support+=ok;cross+=ok&(t['group']!=q['group']);errsum+=np.where(ok,e,0)
 # Require measured photometric corroboration. Same-station evidence alone
 # gets reduced opacity; nearest model visibility always required.
 strong=(cross>=1)&(support>=2);weak=(support>=1)&~strong;keep=strong|weak;weight=np.where(strong,1.,np.where(weak,.44,0.))
 alpha=np.zeros((H,W),'u1');alpha[y,x]=np.uint8(q['alpha'][y,x]*weight+.5)
 image=q['rgb'].copy();image[...,3]=alpha
 path=out/f'north-day-{k}-1141-rgba-private.png';Image.fromarray(image).save(path,compress_level=4)
 dep=np.uint16(np.clip(np.round(q['dist']/3500*65535),0,65535));passid=q['pass'].astype('u2')
 maps={}
 for typ,a in [('depth',dep),('id',passid)]:
  b=np.zeros((H,W,3),'u1');b[...,0]=a>>8;b[...,1]=a&255;name=f'north-day-{k}-1141-{typ}.png';Image.fromarray(b).save(out/name,compress_level=4);maps[typ]=name
 # Palette from strong overlap only, no inferred source colors.
 for i in np.unique(ident[strong]):
  m=strong&(ident==i);n=int(m.sum())
  if n>=15:palette.setdefault(int(i),[]).append((k,ref[m][::max(1,n//1000)]))
 old=int((q['alpha']>127).sum());rows.append(dict(sourceIndex=k,originalSourceAlphaPixels=old,correctedModelVisiblePixels=int(q['eligible'].sum()),crossStationStrongPixels=int(strong.sum()),sameStationOrSingleWeakPixels=int(weak.sum()),zeroedCandidates=int((~keep).sum()),eligibleFraction=float(len(x)/old),meanCorroboratedRGBMAE=float(errsum[keep].sum()/max(1,support[keep].sum()))))
 # Show same source appearance, old allowed alpha, corrected cross support.
 original=q['rgb'][...,:3];oldimg=np.where((q['alpha']>127)[...,None],original,0);newimg=np.where((alpha>0)[...,None],original,0)
 for j,img in enumerate([original,oldimg,newimg]):
  proof.paste(Image.fromarray(img).resize((512,384),Image.Resampling.LANCZOS),(j*512,k*410));dr.text((j*512+4,k*410+387),f'Train {k} | '+['original public image','prior semantic alpha','1141 reprojected consensus'][j],fill='white')
 manifest.append({'key':f'north-day-{k}','mode':'day','sourceFile':str(path),'visibilityTexture':str(out/maps['depth']),'idTexture':str(out/maps['id']),'cameraWorldM':q['C'].tolist(),'rotationWorldToCamera':q['R'].tolist(),'intrinsicsNormalized':(q['K']/[W,H,W,H]).tolist(),'sourceGroup':q['group'],'sourceAttribution':'filipb / Mapillary CC BY-SA 4.0 (same six active 472 images; unchanged original RGB)'})
 print(rows[-1],flush=True)
P=[]
for i,arr in palette.items():
 a=np.concatenate([r for _,r in arr]);P.append({'objectId':i,'object':G[i]['object'],'views':len(arr),'sourceGroups':len(set(k//3 for k,_ in arr)),'sampleCount':len(a),'medianDayRGB':np.median(a,0).tolist(),'p20RGB':np.percentile(a,20,0).tolist(),'p80RGB':np.percentile(a,80,0).tolist()})
report={'triangleCount':len(tri),'modeledObjects':len(G),'sourceCount':6,'rows':rows,'dayPaletteObjects':len(P),'palette':P,'limits':'New 1140 camera geometry; full native-resolution modeled 244 north-object depth and ID, previous conservative source photo mask retained with erosion. Color consistency uses modeled visible points, same ID+depth and cross-station evidence; excludes unsupported pixels. No claim of measured full scene occlusion; unknown or moving foreground can remain. Same source colors, no heldout input. Actual render needed.'}
(out/'report-1141-public.json').write_text(json.dumps(report,indent=2));(out/'manifest-1141-private.json').write_text(json.dumps(manifest,indent=2));proof.save(out/'proof-1141-private.jpg',quality=94);print('1141 complete',sum(q['crossStationStrongPixels'] for q in rows),sum(q['sameStationOrSingleWeakPixels'] for q in rows),len(P),flush=True)

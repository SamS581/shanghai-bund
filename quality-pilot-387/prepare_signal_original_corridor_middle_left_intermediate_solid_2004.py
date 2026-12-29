"""Prepare two bounded physical distant tower fronts from distinctive manual roof fits.
Use the robust training-only photographic colors on front geometry; explicitly infer
unobserved opaque lower and shallow side backing to avoid floating fragments.
No withheld data are used for geometry, colors, or inferred surface values.
"""
import io,json,zipfile,warnings,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=json.loads((R/'original-corridor-middle-left-wide-native-train-cameras-private.json').read_text());F={q['name']:q for q in json.loads((R/'original-corridor-middle-left-intermediate-roof-fit-private.json').read_text())};native={}
for file in sorted(base.glob('*train*.zip')):
 z=zipfile.ZipFile(file);m=json.loads(z.read('manifest.json'));assert m['role']=='train'
 for q in m['images']:
  assert q['role']=='train';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='train'};assert all(c['part']=='train' and poses[c['row']]['role']=='train' for c in C)
# Reduce redundant late-light samples; full 28 camera geometry remains independent.
C=[q for i,q in enumerate(C) if i%2==0 or q['row']==83];assert any(q['row']==83 for q in C);B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);a=next(q for q in C if q['row']==83);camera=B@np.asarray(a['cameraLocalM']);results=[];sheet=Image.new('RGB',(640,600),'#222');draw=ImageDraw.Draw(sheet)
for k,side in enumerate(('narrow_dark','gray_rectangular')):
 l,r=[F[f'{side}_roof_{q}'] for q in ('left','right')];L=np.asarray(l['world']);R0=np.asarray(r['world']);height=(L[2]+R0[2])/2;L[2]=R0[2]=height;span=np.linalg.norm((R0-L)[:2]);assert 45<span<130 and 150<height<400 and max(l['looMedianPx'],r['looMedianPx'])<8
 # Base is explicitly inferred from common local ground datum, and back depth
 # is a shallow envelope, not measured full footprint. No separate upper alpha holes.
 bottom=0.;normal=np.cross(R0-L,[0.,0.,1.]);normal/=np.linalg.norm(normal);normal*=np.sign(normal@(camera-L));assert abs(normal@((camera-L)/np.linalg.norm(camera-L)))>.65;back=-normal*span*.22
 verts=np.array([L+[0,0,bottom-height],R0+[0,0,bottom-height],R0,L]);nx,ny=256,768;x,y=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny);xyz=L+x[...,None]*(R0-L);xyz[...,2]=height*(1-y)+bottom*y;P0=xyz[...,[0,2,1]]*[1,1,-1];colors=[];gates=[];dists=[]
 for cam in C:
  row=cam['row'];p=poses[row];id=str(p['id']);bgr=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),dtype=np.uint8),cv2.IMREAD_COLOR);lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));ray=P0-np.asarray(p['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=dist[...,None];local=ray@np.asarray(p['rotationCameraToWorld']);s=np.arctan2(-local[...,0],local[...,2])/(2*np.pi)+.5;t=.5-np.arcsin(np.clip(local[...,1],-1,1))/np.pi;rgb=cv2.remap(bgr,(s*7680-.5).astype(np.float32),np.clip(t*3840-.5,0,3839).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].copy();del bgr;hh,ww=lab.shape;sem=lab[np.clip((t*hh).astype(int),0,hh-1),np.minimum((s%1*ww).astype(int),ww-1)];colors.append(rgb);gates.append(np.isin(sem,(2,6)));dists.append(dist)
 T=np.stack(colors);Q=np.stack(gates);D=np.stack(dists);A=T.astype(np.float32)/255
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],A,np.nan),axis=0)
 diff=np.mean(abs(A-med),-1);agree=Q&(diff<.085);good=agree.sum(0)>=3;shape=Q.sum(0)>=3;ai=next(i for i,c in enumerate(C)if c['row']==83);anchor=shape&~good&Q[ai];nearest=np.argmin(np.where(agree,D+200*diff,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];texture=np.where(good[...,None],best,T[ai]);visible=good|anchor;assert visible.any();inds=distance_transform_edt(~visible,return_distances=False,return_indices=True);texture[~visible]=texture[inds[0][~visible],inds[1][~visible]]
 # Restrict unsupported lower rows to subdued median color. No invented windows
 # or copied facade patterns on the unmeasured side and base.
 low=y>.78;sample=texture[visible&low] if (visible&low).sum()>30 else texture[visible];backcolor=np.median(sample,axis=0)/255;texture[~visible&low]=np.uint8(backcolor*255);stem=f'original-corridor-middle-left-intermediate-{side}-solid';Image.fromarray(texture).save(R/(stem+'-atlas-private.jpg'),quality=96,subsampling=0);Image.fromarray(np.uint8(visible*255)).save(R/(stem+'-support-private.png'));m=dict(name=side,vertices=verts.tolist(),backVector=back.tolist(),widthM=float(span),roofHeightM=float(height),inferredDepthM=float(span*.22),inferredGroundHeightM=bottom,roofFitMedianPx=[l['medianPx'],r['medianPx']],roofLooMedianPx=[l['looMedianPx'],r['looMedianPx']],backColorEncoded=backcolor.tolist(),strictCorroboratedPixels=int(good.sum()),anchorSupportPixels=int(anchor.sum()),unknownInferredPixels=int((~visible).sum()),atlasPixels=int(visible.size),strictFraction=float(good.mean()),visibleFraction=float(visible.mean()),atlas=stem+'-atlas-private.jpg',support=stem+'-support-private.png',trainingFrames=len(C),selectedForActualTest=bool(good.mean()>=.35 and visible.mean()>=.50),limits='Manual roof corners triangulated across seven training poses; equal-height rectangular front. Opaque lower and shallow back/sides are inferred structural envelope, not surveyed footprint or true hidden surface. Source-only texture support and inferred pixels saved separately.')
 results.append(m);im=Image.fromarray(texture);im.thumbnail((220,270));sheet.paste(im,(5,k*300+20));i=Image.fromarray(np.uint8(visible*255));i.thumbnail((220,270));sheet.paste(i,(280,k*300+20));draw.text((5,k*300+3),f'{side}: strict {m["strictFraction"]:.1%}, source supported {m["visibleFraction"]:.1%}',fill='white');print(side,'strict',round(m['strictFraction'],3),'visible',round(m['visibleFraction'],3),'selected',m['selectedForActualTest'],flush=True)
(R/'original-corridor-middle-left-intermediate-solid-prep-private.json').write_text(json.dumps(results,indent=2));sheet.save(R/'original-corridor-middle-left-intermediate-solid-prep-review-private.jpg',quality=92)

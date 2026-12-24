"""Native photographic projection of the observed map-oriented façade
patches. Texture only where actual cross-supported training depth agrees
with the inferred vertical plane; bounded nearby gaps, no wholesale fill.
"""
import json,ctypes,struct,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
cv2.setNumThreads(1);root=Path('east-lower-native-330');out=Path('east-facade-projection-332');out.mkdir(exist_ok=True);D=np.load('east-facade-mesh-332/geometry.npz');P=np.ascontiguousarray(D['vertices'],'f4');F=np.ascontiguousarray(D['triangles'],'u4');G=D['group'];V=len(P);O=np.array([58.79286488137843,2.0385003113340723,226.02270036709996]);rgb0=np.ones_like(P,'f4')
meta=json.load(open(root/'metrics.json'));fit=json.load(open('east-planes-331/report.json'));held=set(fit['heldReferenceOrdinals']);poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
front=np.array([1.,.075,0.],np.float32);front/=np.linalg.norm(front);right=np.array([0,0,1.],np.float32);up=np.cross(right,front);R=np.stack([right,-up,front])
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
def raster(q,W,H,f,rgb=rgb0):
 C=np.asarray(q['cameraLocalM']);pc=(P-C)@R.T;z=pc[:,2];K=np.array([[f,0,W/2-.5],[0,f,H/2-.5],[0,0,1]]);pr=np.ascontiguousarray(np.column_stack([pc[:,:2]/z[:,None]*f+[W/2-.5,H/2-.5],z]),'f4');dep=np.full((H,W),np.inf,'f4');col=np.zeros((H,W,3),'f4');lib.render_color(pr.ctypes.data,np.ascontiguousarray(rgb,'f4').ctypes.data,F.ctypes.data,len(F),W,H,dep.ctypes.data,col.ctypes.data);return C,K,dep,col,pr
def photo(q,W,H,f):
 yy,xx=np.mgrid[0:H,0:W].astype('f4');ray=np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],-1)@R;v=ray@np.array(q['rotationCameraToWorld']);norm=np.linalg.norm(v,axis=-1);lon=np.arctan2(v[...,0],-v[...,2])%(2*np.pi);lat=np.arcsin(np.clip(v[...,1]/norm,-1,1))
 with Image.open('full-originals/'+q['id']+'.jpg') as im:I=np.array(im.convert('RGB'));w,h=im.size
 im=cv2.remap(I,(lon*w/(2*np.pi)-.5).astype('f4'),((.5-lat/np.pi)*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 return ray,im,lon,lat
rows=[];sources=[];cols=[];weights=[]
for i,r in enumerate(meta['referenceViews']):
 if i in held:continue
 q=poses[r['id']];assert q['role']=='train';W,H,f=1536,768,1120.;C,K,z,_,pr=raster(q,W,H,f);ray,im,lon,lat=photo(q,W,H,f);d=np.load(root/(q['id']+'-east.npz'));actual=cv2.resize(d['depth'],(W,H),interpolation=cv2.INTER_NEAREST);measured=cv2.resize(np.uint8(d['valid']),(W,H),interpolation=cv2.INTER_NEAREST)>0
 mask=np.isfinite(z);tol=np.where(mask,np.maximum(20,z*.045),0.);direct=mask&measured&(np.abs(actual-z)<tol)
 near=cv2.dilate(np.uint8(direct),np.ones((5,5),np.uint8))>0;occluded=mask&measured&(actual<z-np.maximum(25,np.where(mask,z,0)*.05))
 lab=np.array(Image.open('capture/train/'+q['id']+'-labels.png'));lh,lw=lab.shape;u=(lon*lw/(2*np.pi)-.5).astype('f4');v=((.5-lat/np.pi)*lh-.5).astype('f4');cls=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 allow=cv2.remap(cv2.dilate(np.uint8(np.isin(lab,[2,3])),np.ones((3,3),np.uint8)),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 valid=mask&near&~occluded&allow&~np.isin(cls,[10,11,12,13,14,15,16,17,18]);direct&=valid
 dtype=np.zeros((H,W),'u2');dtype[valid]=np.rint(np.clip(z[valid]/2400,0,1)*65535).astype('u2');name=f'east-facade-{i:02d}';cfile=name+'.webp';dfile=name+'-depth.png'
 Image.fromarray(np.dstack([im,np.uint8(valid)*255]),'RGBA').save(out/cfile,quality=96,method=2);Image.fromarray(np.dstack([np.uint8(dtype>>8),np.uint8(dtype),np.zeros(dtype.shape,'u1'),np.uint8(valid)*255]),'RGBA').save(out/dfile,compress_level=3)
 row={'id':name,'colorFile':cfile,'depthFile':dfile,'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@(C-O)).tolist(),'intrinsicsNormalized':[f/W,f/H,.5,.5],'geometryPixels':int(mask.sum()),'directSupportedPixels':int(direct.sum()),'actualSupportedPixels':int(valid.sum()),'boundedNeighborPixels':int((valid&~direct).sum()),'closerMeasuredOccludedPixels':int(occluded.sum())};rows.append(row);sources.append((C,K,im.astype('f4')/255,np.where(valid,z,0),valid))
 u,v,dd=pr.T;ix=np.clip(np.rint(u).astype(int),0,W-1);iy=np.clip(np.rint(v).astype(int),0,H-1);ok=(u>=0)&(v>=0)&(u<W)&(v<H)&valid[iy,ix]&(abs(z[iy,ix]-dd)<np.maximum(6,dd*.01));col=cv2.remap(im.astype('f4')/255,u.reshape(-1,1),v.reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(V,3);cols.append(col);weights.append(ok.astype('f4'));print(row['id'],row['directSupportedPixels'],row['actualSupportedPixels'],row['closerMeasuredOccludedPixels'],flush=True)
C=np.stack(cols);W=np.stack(weights);count=W.sum(0);obs=count>=2;avg=(C*W[...,None]).sum(0)/np.maximum(count[:,None],1);dev=np.abs(C-avg).mean(-1);rw=W*np.exp(-(dev/.18)**2);rgb=(C*rw[...,None]).sum(0)/np.maximum(rw.sum(0)[:,None],1e-6)
for g in np.unique(G):
 known=(G==g)&obs;miss=(G==g)&~obs
 if not known.any():known=(G==g)&(count>0)
 if known.any():
  idx=np.flatnonzero(known);rgb[miss]=rgb[idx[cKDTree(P[idx]).query(P[miss])[1]]]
 else:rgb[miss]=[.43,.43,.43]
rgb=np.ascontiguousarray(np.clip(rgb,0,1),'f4')
np.savez_compressed(out/'model.npz',vertices=P,triangles=F,rgb=rgb,group=G,observed=obs,sourceCounts=count)
with (out/'east-facades-dusk-332.bin').open('wb') as b:b.write(struct.pack('<II',V,F.size));b.write(P.astype('<f4').tobytes());b.write(rgb.astype('<f4').tobytes());b.write(F.astype('<u4').tobytes())
projection={'source':'Mapillary andreymaznyak CC BY-SA4.0, native training-photo colors conditioned by actual cross-supported long-baseline depth','origin':O.tolist(),'maxDepthM':2400,'maxSourcesResident':3,'sources':rows,'limits':'Measured-supported plane patches only; bounded 2px stereo-neighbor texture support; closer measured foreground excluded. No holdout reference map used for fitting or texture; whole-photo holdouts evaluation only.'};(out/'projection.json').write_text(json.dumps(projection,indent=2))
holds=sorted([q for q in poses.values() if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2]);report=[];grid=Image.new('RGB',(1152,3*235),'#222222');draw=ImageDraw.Draw(grid)
for j,k in enumerate([5,15,25]):
 q=holds[k];assert q['role']=='holdout';W,H,f=768,384,560.;C,K,z,static,pr=raster(q,W,H,f,rgb);ray,im,_,_=photo(q,W,H,f);mask=np.isfinite(z);yy,xx=np.where(mask);world=ray[yy,xx]*z[yy,xx,None]+C
 cols=[];weights=[]
 for CC,KK,im0,dep,ok in sorted(sources,key=lambda x:np.linalg.norm(x[0]-C))[:3]:
  HH,WW=dep.shape;pc=(world-CC)@R.T;dd=pc[:,2];u=(pc[:,0]/dd*KK[0,0]+KK[0,2]).astype('f4');v=(pc[:,1]/dd*KK[1,1]+KK[1,2]).astype('f4');ix=np.clip(np.rint(u).astype(int),0,WW-1);iy=np.clip(np.rint(v).astype(int),0,HH-1);valid=(u>=0)&(v>=0)&(u<WW)&(v<HH)&ok[iy,ix]&(abs(dep[iy,ix]-dd)<np.maximum(6,dd*.009))
  col=np.concatenate([cv2.remap(im0,u[k:k+16000].reshape(-1,1),v[k:k+16000].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3) for k in range(0,len(u),16000)]);cols.append(col);weights.append(valid.astype('f4')/(1+np.linalg.norm(CC-C)/30))
 col=np.stack(cols);weight=np.stack(weights);best=np.argmax(weight,axis=0);first=col[best,np.arange(len(xx))];w=weight*(1-np.clip((np.abs(col-first).mean(-1)-.05)/.15,0,1));keep=w.sum(0)>0;pred=static.copy();pred[yy[keep],xx[keep]]=(col*w[...,None]).sum(0)[keep]/w.sum(0)[keep,None]
 inner=cv2.erode(np.uint8(mask),np.ones((3,3),np.uint8))>0;ref=im.astype('f4')/255;ea=float(np.abs(ref[inner]-static[inner]).mean());eb=float(np.abs(ref[inner]-pred[inner]).mean());report.append({'holdoutOrdinal':k,'fixedInteriorPixels':int(inner.sum()),'staticMAE':ea,'projectedMAE':eb,'actualSourceSupportFraction':float(keep.mean())})
 for i,(qimg,label) in enumerate([(ref,'Withheld photograph'),(np.where(mask[...,None],static,.16),'Baked observed planes'),(np.where(mask[...,None],pred,.16),'Photo-projected planes')]):
  t=Image.fromarray(np.uint8(np.clip(qimg,0,1)*255)).resize((384,192),Image.Resampling.LANCZOS);grid.paste(t,(384*i,235*j+24));draw.text((384*i+5,235*j+4),label,fill='white')
 draw.text((388,235*j+218),f'MAE {ea:.3f} → {eb:.3f}',fill='white')
grid.save(out/'holdout-comparison.jpg',quality=93)
res={'vertices':V,'triangles':len(F),'trainingTextureViews':len(rows),'actualColorSupportedPixels':sum(r['actualSupportedPixels'] for r in rows),'directDepthSupportedPixels':sum(r['directSupportedPixels'] for r in rows),'closerMeasuredOccludedPixels':sum(r['closerMeasuredOccludedPixels'] for r in rows),'observedVertices':int(obs.sum()),'holdouts':report,'meanStaticMAE':float(np.mean([r['staticMAE'] for r in report])),'meanProjectedMAE':float(np.mean([r['projectedMAE'] for r in report])),'limits':projection['limits']};(out/'report.json').write_text(json.dumps(res,indent=2));print(res)

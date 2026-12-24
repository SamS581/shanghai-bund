"""One coherent, calibrated high-section mesh of Shanghai Tower, SWFC and
Jin Mao. Training-only native panorama color projection, sparse measured
foreground occlusion gate, explicit approximate/unobserved geometry.
Whole-photo holdouts only enter the final CPU benchmark.
"""
import argparse,json,ctypes,struct
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
cv2.setNumThreads(1);p=argparse.ArgumentParser();p.add_argument('--geometry',type=Path,default=Path('three-tower-upper-322/geometry.npz'));p.add_argument('--measured-swfc-opening',action='store_true');p.add_argument('--sources',type=int,default=18);p.add_argument('--size',type=int,default=768);p.add_argument('--out',type=Path,default=Path('upper-skyline-324'));a=p.parse_args();out=a.out;out.mkdir(exist_ok=True,parents=True)
O=np.array([58.79286488137843,2.0385003113340723,226.02270036709996]);D=np.load(a.geometry);P=D['vertices'].copy();F=np.ascontiguousarray(D['triangles'],'u4');G=D['group'];V=len(P);cal=json.load(open('three-towers-320/calibration.json'))['landmarks'];fit=json.load(open('three-tower-width-323/holdout-report.json'));scales={r['tower']:(r['candidateScale'] if r['accepted'] else 1.) for r in fit};
if a.measured_swfc_opening:scales['SWFCroof']=1.
for i,r in enumerate(cal):
 sel=G==i;axis=np.asarray(r['correctedAxisXZ']);P[np.ix_(sel,[0,2])]=axis+(P[np.ix_(sel,[0,2])]-axis)*scales.get(r['tower'],1.)
S=a.size;fov=34.;f=S/2/np.tan(np.radians(fov/2));target=np.array([1515.,475.,365.])
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p];rgb0=np.ones_like(P,'f4')
poses=json.load(open('capture/poses.json'))['poses'];train=sorted([q for q in poses if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);hold=sorted([q for q in poses if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2])
def raster(q,rgb=rgb0):
 C=np.array(q['cameraLocalM']);fw=target-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);K=np.array([[f,0,S/2-.5],[0,f,S/2-.5],[0,0,1]])
 pc=(P-C)@R.T;zz=pc[:,2];pr=np.ascontiguousarray(np.column_stack([pc[:,:2]/zz[:,None]*f+S/2-.5,zz]),'f4');z=np.full((S,S),np.inf,'f4');color=np.zeros((S,S,3),'f4');lib.render_color(pr.ctypes.data,np.ascontiguousarray(rgb,'f4').ctypes.data,F.ctypes.data,len(F),S,S,z.ctypes.data,color.ctypes.data)
 return C,R,K,z,color,pr
def source_rgb(q,C,R,K):
 yy,xx=np.mgrid[0:S,0:S].astype('f4');ray=np.stack([(xx-K[0,2])/f,(yy-K[1,2])/f,np.ones_like(xx)],-1)@R
 rot=np.array(q['rotationCameraToWorld']);v=ray@rot;n=np.linalg.norm(v,axis=-1);lon=np.arctan2(v[...,0],-v[...,2])%(2*np.pi);lat=np.arcsin(np.clip(v[...,1]/n,-1,1))
 with Image.open('full-originals/'+q['id']+'.jpg') as im:I=np.asarray(im.convert('RGB'));W,H=im.size
 u=(lon*W/(2*np.pi)-.5).astype('f4');v=((.5-lat/np.pi)*H-.5).astype('f4');photo=cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 return ray,photo,lon,lat
def observed_foreground(q,C,R,K,z):
 # Original cross-supported radial stereo samples converted into this
 # perspective camera. Only substantially closer measured surfaces exclude
 # the inferred tower. No invented depth for holes or sky.
 d=np.load('capture/depth/'+q['id']+'.npz');H,W=d['shape'];ix=d['index'];dep=d['depth'];az=(ix%W+.5)/W*2*np.pi;el=(.5-(ix//W+.5)/H)*np.pi;Q=np.array(q['rotationCameraToWorld'])
 v=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1)@Q.T
 pc=(v*dep[:,None])@R.T;D=pc[:,2];u=np.rint(pc[:,0]/np.maximum(D,.1)*f+K[0,2]).astype(int);v=np.rint(pc[:,1]/np.maximum(D,.1)*f+K[1,2]).astype(int)
 good=(D>15)&(u>=0)&(u<S)&(v>=0)&(v<S)&(d['agree']>=2)
 near=np.full((S,S),100000.,'f4');cnt=np.zeros((S,S),'u2');np.minimum.at(near,(v[good],u[good]),D[good]);np.add.at(cnt,(v[good],u[good]),1)
 # At this source resolution a 5px neighborhood is about 6 native pixels.
 # Require more than one reliable measurement to avoid a rogue pixel.
 near=cv2.erode(near,np.ones((5,5),np.uint8));cnt=cv2.boxFilter(cnt.astype('f4'),-1,(5,5),normalize=False)
 tol=np.maximum(35.,z*.07);fg=(cnt>=2)&np.isfinite(z)&(near<z-tol)
 return fg,int(good.sum())
def sample_photo(q):
 C,R,K,z,_,pr=raster(q);ray,im,lon,lat=source_rgb(q,C,R,K);mask=np.isfinite(z)
 lab=np.asarray(Image.open('capture/train/'+q['id']+'-labels.png'));H,W=lab.shape;u=(lon*W/(2*np.pi)-.5).astype('f4');v=((.5-lat/np.pi)*H-.5).astype('f4')
 cls=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);sky=cv2.erode(np.uint8(lab==10),np.ones((3,3),np.uint8));sky=cv2.remap(sky,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 build=cv2.dilate(np.uint8(np.isin(lab,[2,3])),np.ones((3,3),np.uint8));build=cv2.remap(build,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 fg,depthCount=observed_foreground(q,C,R,K,z)
 valid=mask&build&~sky&~fg&~np.isin(cls,[11,12,13,14,15,16,17,18])
 # Strict model interior: avoid sky-colored edge blur and source bleeding.
 valid&=cv2.erode(np.uint8(mask),np.ones((3,3),np.uint8))>0
 return C,R,K,im,z,valid,pr,dict(geometryPixels=int(mask.sum()),supportedPixels=int(valid.sum()),measuredCloserExcluded=int((fg&mask).sum()),reliableProjectedDepthSamples=depthCount,skyExcluded=int((sky&mask).sum()))
sources=[];rows=[];colors=[];weights=[]
for j,k in enumerate(np.linspace(0,len(train)-1,a.sources).astype(int)):
 q=train[k];assert q['role']=='train';C,R,K,im,z,valid,pr,stat=sample_photo(q)
 dtype=np.zeros((S,S),'u2');dtype[valid]=np.rint(np.clip(z[valid]/2400,0,1)*65535).astype('u2');name=f'upper-towers-{j:02d}'
 photo=name+'.webp';depth=name+'-depth.png';Image.fromarray(np.dstack([im,np.uint8(valid)*255]),'RGBA').save(out/photo,quality=95,method=2);Image.fromarray(np.dstack([np.uint8(dtype>>8),np.uint8(dtype),np.zeros(dtype.shape,'u1'),np.uint8(valid)*255]),'RGBA').save(out/depth,compress_level=3)
 row={'id':name,'colorFile':photo,'depthFile':depth,'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@(C-O)).tolist(),'intrinsicsNormalized':[K[0,0]/S,K[1,1]/S,(K[0,2]+.5)/S,(K[1,2]+.5)/S],**stat};rows.append(row);sources.append((C,R,K,im.astype('f4')/255,np.where(valid,z,0),valid))
 u,v,d=pr.T;ix=np.clip(np.rint(u).astype(int),0,S-1);iy=np.clip(np.rint(v).astype(int),0,S-1);ok=(u>=0)&(v>=0)&(u<S)&(v<S)&valid[iy,ix]&(np.abs(z[iy,ix]-d)<np.maximum(5,d*.008))
 col=np.concatenate([cv2.remap(im.astype('f4')/255,u[l:l+16000].reshape(-1,1),v[l:l+16000].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3) for l in range(0,V,16000)])
 colors.append(col);weights.append(ok.astype('f4'));print(name,stat,flush=True)
C=np.stack(colors);W=np.stack(weights);count=W.sum(0);obs=count>=2;avg=(C*W[...,None]).sum(0)/np.maximum(count[:,None],1);dev=np.abs(C-avg).mean(-1);rw=W*np.exp(-(dev/.14)**2);rgb=(C*rw[...,None]).sum(0)/np.maximum(rw.sum(0)[:,None],1e-6)
# Vertex fallback is explicit inferred color for unseen geometry. Use
# nearest same-component geometry with height emphasized rather than
# averaging three buildings or inventing signage.
for i,r in enumerate(cal):
 good=(G==i)&obs;miss=(G==i)&~obs
 if not good.any():rgb[miss]=[.43,.44,.46];continue
 axis=np.array(r['correctedAxisXZ']);pp=P.copy();pp[:,0]=axis[0]-np.abs(P[:,0]-axis[0]);pp[:,1]*=3;ids=np.flatnonzero(good);idx=cKDTree(pp[ids]).query(pp[miss])[1];rgb[miss]=rgb[ids[idx]]
rgb=np.ascontiguousarray(np.clip(rgb,0,1),'f4')
np.savez_compressed(out/'model.npz',vertices=P,triangles=F,rgb=rgb,group=G,sourceCounts=count,observed=obs)
with (out/'upper-towers-dusk.bin').open('wb') as b:b.write(struct.pack('<II',V,F.size));b.write(P.astype('<f4').tobytes());b.write(rgb.astype('<f4').tobytes());b.write(F.astype('<u4').tobytes())
meta={'source':'Mapillary andreymaznyak CC BY-SA 4.0, original training panoramas; CP320 calibrated approximate upper structural geometry','origin':O.tolist(),'maxDepthM':2400,'maxSourcesResident':3,'sources':rows,'limits':'Only upper geometry; nearer actual cross-supported stereo depth excludes foreground color; actual building semantic support; depth consistency predicted from coherent approximate structure, unobserved vertex fallback inferred. No whole-photo holdout used.'};(out/'projection.json').write_text(json.dumps(meta,indent=2))
results=[];grid=Image.new('RGB',(1080,3*280),'#222222');draw=ImageDraw.Draw(grid)
for j,k in enumerate([5,15,25]):
 q=hold[k];assert q['role']=='holdout';C,R,K,z,static,pr=raster(q,rgb);ray,im,_,_=source_rgb(q,C,R,K);mask=np.isfinite(z);yy,xx=np.where(mask);world=ray[yy,xx]*z[yy,xx,None]+C
 cols=[];weights=[]
 for CC,RR,KK,photo,dep,valid in sorted(sources,key=lambda s:np.linalg.norm(s[0]-C))[:3]:
  pc=(world-CC)@RR.T;d=pc[:,2];u=(pc[:,0]/d*f+KK[0,2]).astype('f4');v=(pc[:,1]/d*f+KK[1,2]).astype('f4');ix=np.clip(np.rint(u).astype(int),0,S-1);iy=np.clip(np.rint(v).astype(int),0,S-1);ok=(u>=0)&(v>=0)&(u<S)&(v<S)&valid[iy,ix]&(np.abs(dep[iy,ix]-d)<np.maximum(5,d*.009))
  col=np.concatenate([cv2.remap(photo,u[l:l+16000].reshape(-1,1),v[l:l+16000].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3) for l in range(0,len(u),16000)])
  cols.append(col);weights.append(ok.astype('f4')/(1+np.linalg.norm(CC-C)/30))
 col=np.stack(cols);weight=np.stack(weights);best=np.argmax(weight,axis=0);first=col[best,np.arange(len(xx))];w=weight*(1-np.clip((np.abs(col-first).mean(-1)-.05)/.15,0,1));keep=w.sum(0)>0;pred=static.copy();pred[yy[keep],xx[keep]]=(col*w[...,None]).sum(0)[keep]/w.sum(0)[keep,None]
 inner=cv2.erode(np.uint8(mask),np.ones((3,3),np.uint8))>0;ref=im.astype('f4')/255;ea=float(np.abs(ref[inner]-static[inner]).mean());eb=float(np.abs(ref[inner]-pred[inner]).mean());np.savez_compressed(out/f'holdout-{k}-diagnostic.npz',reference=ref,static=static,projected=pred,mask=mask,interior=inner);results.append({'holdoutOrdinal':k,'fixedInteriorPixels':int(inner.sum()),'staticMAE':ea,'projectedMAE':eb,'photoSupportFraction':float(keep.mean())})
 Y,X=np.where(mask);box=(X.min()-8,Y.min()-8,X.max()+9,Y.max()+9)
 for i,(T,label) in enumerate([(ref,'Withheld photograph'),(np.where(mask[...,None],static,.20),'Baked upper surfaces'),(np.where(mask[...,None],pred,.20),'Projected upper surfaces')]):
  ii=Image.fromarray(np.uint8(np.clip(T,0,1)*255)).crop(box);ii.thumbnail((350,235),Image.Resampling.LANCZOS);x=i*360;y=j*280;grid.paste(ii,(x+(360-ii.width)//2,y+27));draw.text((x+5,y+5),label+f' — view {k}',fill='white')
 draw.text((365,j*280+258),f'Interior MAE {ea:.3f} → {eb:.3f}',fill='white')
grid.save(out/'heldout-comparison.jpg',quality=93)
report={'vertices':V,'triangles':len(F),'trainViews':len(rows),'widthScales':scales,'supportedColorPixels':sum(r['supportedPixels'] for r in rows),'closerDepthExcludedPixels':sum(r['measuredCloserExcluded'] for r in rows),'skyExcludedPixels':sum(r['skyExcluded'] for r in rows),'observedColorVertices':int(obs.sum()),'inferredColorVertices':int((~obs).sum()),'holdouts':results,'meanStaticMAE':float(np.mean([r['staticMAE'] for r in results])),'meanProjectedMAE':float(np.mean([r['projectedMAE'] for r in results])),'limits':meta['limits']};(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

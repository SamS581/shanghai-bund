"""Expand calibrated northern facade evidence beyond seven wide-baseline
training crops. Select additional original 7680x3840 TRAIN camera stations
only; exact corrected model z/ID, conservative building label, native sky
color contour and nearer actual stereo occluder gate. No heldouts or fit to
candidate target render, no invented source color. Output private."""
import json,numpy as np,cv2,struct,subprocess
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter,distance_transform_edt
p=Path('quality-pilot-387');s=p/'north-context-1016';d=s/'joint-bank-1091';out=d/'dense-training-1117';out.mkdir(exist_ok=True);cv2.setNumThreads(1)
G=json.load(open(s/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));old=[q for q in json.load(open(s/'views-1016-private.json')) if q['role']=='train'];poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];oldC=np.array([q['C'] for q in old]);W,H=900,640;F=1700.;T=np.array([340.,93.,-1050.]);yy,xx=np.mgrid[:H,:W];rays=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1);V=[];used=set()
for z in np.linspace(-190,285,25):
 choices=[q for q in poses if q['id'] not in used and np.min(np.linalg.norm(oldC-q['cameraLocalM'],axis=1))>4.]
 if not choices:break
 q=min(choices,key=lambda q:abs(q['cameraLocalM'][2]-z));used.add(q['id']);cp=np.array(q['cameraLocalM']);fw=T-cp;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);V.append({'name':f'train-dense-{len(V):02d}','C':cp.tolist(),'R':R.tolist(),'pose':q})
tri=[]
for i,g in enumerate(G):
 o=C.get(str(i),g);v=np.asarray(o['V'],np.float32)
 for face in o['F']:
  for j in range(1,len(face)-1):tri.append((v[face[0]],v[face[j]],v[face[j+1]],i))
ip=out/'dense.in';op=out/'dense.out'
with open(ip,'wb') as f:
 f.write(struct.pack('iiiif',len(tri),len(V),W,H,F))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in V:f.write(np.array(q['C'],np.float32).tobytes()+np.array(q['R'],np.float32).tobytes())
subprocess.run(['/tmp/raster-city-975',str(ip),str(op)],check=True)
rows=[];pro=Image.new('RGB',(1250,((len(V)+4)//5)*198),'#222');dr=ImageDraw.Draw(pro)
norm=np.linalg.norm(rays,axis=-1)
with open(op,'rb') as f:
 for j,q in enumerate(V):
  q0=q.pop('pose');sid=q0['id'];IDs=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);Z=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);ray=rays@np.array(q['R'])@np.array(q0['rotationCameraToWorld']);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
  im=np.asarray(Image.open(Path('native-route-train')/(sid+'.jpg')).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);L=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));lh,lw=L.shape;L0=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];building=minimum_filter((L0==2).astype('u1'),size=5)>0;sky=minimum_filter((L0==10).astype('u1'),size=5)>0
  col=rgb.astype('f4')/255.;x=(xx-W/2)/W;y=(yy-H/2)/H;A=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1);fitMask=sky&(yy<470);X=A[fitMask][::10];Y=col[fitMask][::10]
  if len(X)>100:
   b=np.linalg.lstsq(X,Y,rcond=None)[0]
   for _ in range(2):
    e=np.abs(X@b-Y).mean(-1);ok=e<max(.014,np.quantile(e,.85));b=np.linalg.lstsq(X[ok],Y[ok],rcond=None)[0]
   e=np.abs(col-A@b).mean(-1);gr=col.mean(-1);g=cv2.blur(gr,(7,7));std=np.sqrt(np.maximum(cv2.blur(gr*gr,(7,7))-g*g,0.));cand=(e<.034)&(std<.028)&(yy<510);_,cc=cv2.connectedComponents(cand.astype('u1'),8);seed=np.unique(cc[cand&sky]);seed=seed[seed>0];sky2=np.isin(cc,seed);building&=~(cv2.dilate(sky2.astype('u1'),np.ones((3,3),'u1'))>0)
  # Depth NPZ from exact original spherical camera. Project supported points
  # to rectified crop, reject model pixels with evidence of nearer geometry.
  D=np.load(Path('capture/depth')/(sid+'.npz'));dh,dw=D['shape'];vi,ui=np.divmod(D['index'],dw);lon=(ui+.5)/dw*2*np.pi;lat=(.5-(vi+.5)/dh)*np.pi;rr=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);P=(rr@np.array(q0['rotationCameraToWorld']).T*D['depth'][:,None])@np.array(q['R']).T;zz=P[:,2];px=P[:,0]/np.maximum(zz,.001)*F+W/2;py=P[:,1]/np.maximum(zz,.001)*F+H/2;ok=(zz>1)&(px>1)&(px<W-1)&(py>1)&(py<H-1)&(D['agree']>=1);M=np.full((H,W),np.inf,'f4');np.minimum.at(M,(py[ok].astype(int),px[ok].astype(int)),zz[ok]);finite=np.isfinite(M);dd,near=distance_transform_edt(~finite,return_indices=True);nearest=M[tuple(near)];nearer=(dd<7)&(nearest<Z-np.maximum(12,.055*Z));geom=(IDs>=0)&(Z>100)&(Z<3000);keep=geom&building&~nearer
  alpha=np.minimum(cv2.distanceTransform(keep.astype('u1'),cv2.DIST_L2,3)/2.5,1.);rgba=np.concatenate([rgb,np.uint8(alpha*255)[...,None]],-1);name=q['name'];Image.fromarray(rgba).save(out/(name+'-rgba-private.png'));np.savez_compressed(out/(name+'-visibility-private.npz'),ids=IDs,radial=Z*norm,keep=keep)
  q.update({'F':F,'shape':[H,W],'role':'train','qualifiedPixels':int(keep.sum()),'nearerOcclusionExcluded':int((nearer&geom&building).sum())});rows.append(q);t=rgb.copy();t[~keep]=(t[~keep]*.17).astype('u1');X=(j%5)*250;Y=(j//5)*198;pro.paste(Image.fromarray(t).resize((250,178)),(X,Y));dr.text((X+3,Y+180),name+' '+str(int(keep.sum())),fill='white');print(name,int(keep.sum()),flush=True)
(out/'views-1117-private.json').write_text(json.dumps(rows,indent=2));(out/'report-1117-public.json').write_text(json.dumps({'newTrainingViews':len(rows),'qualifiedSingleViewPixels':sum(q['qualifiedPixels'] for q in rows),'nearOcclusionExclusions':sum(q['nearerOcclusionExcluded'] for q in rows),'limits':'Additional original-resolution TRAIN crops only. Model ID/depth gate, conservative source building/sky and nearer measured occluder gate. These are source evidence, not multi-view cross-validated atlas or new rendered quality.'},indent=2));pro.save(out/'proof-1117-private.jpg',quality=92)

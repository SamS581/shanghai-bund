"""Measure repeatedly observed low north-bank lighting on the actual mapped
vertical faces from direct 7680x3840 route TRAIN panoramas. Unlike the
cross-river context references, source directions are the actual Bund walk.
Only corroborated luminous world cells on visible authored faces. A source
surface registration remains a candidate, not measured architectural 3D."""
import json,numpy as np,cv2,struct,subprocess
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter,distance_transform_edt
p=Path('quality-pilot-387');d=p/'north-native-low-lights-1183';d.mkdir(exist_ok=True);cv2.setNumThreads(1)
G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));CAND=json.load(open(p/'north-context-1016/joint-bank-1091/geometry-1091-private.json'))
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
# A telephoto-equivalent crop at native angular sampling, covering riverbank
# visible from the walkway. Use separated stations and no holdouts.
W,H=1200,400;fx=fy=1320.;xx,yy=np.meshgrid(np.arange(W),np.arange(H));rays=np.stack(((xx+.5-W/2)/fx,(yy+.5-H/2)/fy,np.ones_like(xx)),axis=-1);T=np.array([625.,20.,-1100.]);V=[];used=set()
for z in np.linspace(-185,265,16):
 q=min([q for q in poses if q['id'] not in used],key=lambda q:abs(q['cameraLocalM'][2]-z));used.add(q['id']);cp=np.array(q['cameraLocalM']);fw=T-cp;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);V.append({'name':f'train-{len(V):02d}','C':cp.tolist(),'R':R.tolist(),'pose':q})
tri=[];faces={};cellsize=1.6
for i,g in enumerate(G):
 o=CAND.get(str(i),g);v=np.asarray(o['V'],np.float32);center=v.mean(0)
 for j,face in enumerate(o['F']):
  key=i*1000+j
  for k in range(1,len(face)-1):tri.append((v[face[0]],v[face[k]],v[face[k+1]],key))
  Q=v[face]
  if len(Q)!=4:continue
  bw=Q[np.argsort(Q[:,1])[:2]];A=bw[0].copy();B=bw[1].copy();T0=B-A;T0[1]=0;w=np.linalg.norm(T0);h=float(Q[:,1].max()-Q[:,1].min());ylo=float(Q[:,1].min());yhi=min(45.,float(Q[:,1].max()))
  if w<2.5 or h<5. or yhi-ylo<3.0:continue
  T0/=w;N=np.array([T0[2],0,-T0[0]])
  if np.dot(N,(A+B)/2-center)<0:N=-N
  nu=int(np.ceil(w/cellsize));nv=int(np.ceil((yhi-ylo)/cellsize));faces[key]={'objectId':i,'object':g['object'],'face':j,'cornersWorld':Q.tolist(),'A':A.tolist(),'T':T0.tolist(),'N':N.tolist(),'widthM':float(w),'y0':ylo,'y1':yhi,'nu':nu,'nv':nv}
print('1183 views/faces',len(V),len(faces),flush=True)
ip=d/'raster.in';op=d/'raster.out'
with open(ip,'wb') as f:
 f.write(struct.pack('ii',len(tri),len(V)))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in V:f.write(np.array(q['C'],np.float32).tobytes()+np.array(q['R'],np.float32).tobytes()+struct.pack('iiffff',W,H,fx,fy,W/2,H/2))
subprocess.run(['/tmp/raster-calibrated-1107',str(ip),str(op)],check=True)
# Per-face cells hold observations separated by camera. "Bright" requires
# local contrast, source building semantics, and exact projected face
# visibility. Exclude sky/water/nearer stereo geometry.
cells={};proof=Image.new('RGB',(1200,((len(V)+2)//3)*158),'#222');draw=ImageDraw.Draw(proof);rows=[]
with open(op,'rb') as f:
 for j,q in enumerate(V):
  q0=q.pop('pose');sid=q0['id'];ids=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);Z=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);R=np.array(q['R']);cp=np.array(q['C']);ray=rays@R@np.array(q0['rotationCameraToWorld']);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
  im=np.asarray(Image.open(Path('native-route-train')/(sid+'.jpg')).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);L=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));lh,lw=L.shape;L0=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];building=(L0==2);building=(cv2.dilate(building.astype('u1'),np.ones((3,3),'u1'))>0)&~np.isin(L0,[8,9,10,11,12,13,14,15,16,17,18])
  D=np.load(Path('capture/depth')/(sid+'.npz'));dh,dw=D['shape'];vi,ui=np.divmod(D['index'],dw);lon=(ui+.5)/dw*2*np.pi;lat=(.5-(vi+.5)/dh)*np.pi;rr=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);P=(rr@np.array(q0['rotationCameraToWorld']).T*D['depth'][:,None])@R.T;zz=P[:,2];px=P[:,0]/np.maximum(zz,.001)*fx+W/2;py=P[:,1]/np.maximum(zz,.001)*fy+H/2;good=(zz>1)&(px>1)&(px<W-1)&(py>1)&(py<H-1)&(D['agree']>=1);dep=np.full((H,W),np.inf,'f4');np.minimum.at(dep,(py[good].astype(int),px[good].astype(int)),zz[good]);finite=np.isfinite(dep)
  if finite.any():di,near=distance_transform_edt(~finite,return_indices=True);nearer=(di<6)&(dep[tuple(near)]<Z-np.maximum(10.,.045*Z))
  else:nearer=np.zeros(Z.shape,bool)
  col=rgb.astype('f4')/255;luma=col@np.array([.2126,.7152,.0722]);blur=cv2.blur(luma,(13,13));contrast=luma-blur
  # Clip to actual visible face low vertical band. Do not consider water,
  # high towers, or unsupported sky. Small saturated lights remain valid.
  geo=(Z>180)&(Z<2500)&(ids>=0)&building&~nearer
  xyz=np.zeros((*Z.shape,3),np.float32);safe=np.where(geo,Z,0.);xyz[:]=(rays*safe[...,None])@R+cp
  geo&=(xyz[...,1]>-.5)&(xyz[...,1]<44.8)
  bright=(luma>.65)&((contrast>.065)|(luma>.82))
  usedPx=0;brightPx=0
  for key in np.unique(ids[geo]):
   f0=faces.get(int(key))
   if f0 is None:continue
   sel=geo&(ids==key)
   if sel.sum()<4:continue
   Q=xyz[sel];uu=(Q-np.array(f0['A']))@np.array(f0['T']);vv=Q[:,1]-f0['y0'];ii=np.minimum(f0['nu']-1,np.maximum(0,(uu/cellsize).astype(int)));jj=np.minimum(f0['nv']-1,np.maximum(0,(vv/cellsize).astype(int)));K=jj*f0['nu']+ii;ymax=col[sel];B0=bright[sel];l0=luma[sel]
   usedPx+=int(sel.sum());brightPx+=int(B0.sum())
   for k in np.unique(K):
    s=K==k
    if s.sum()<1:continue
    b=B0[s];cv=ymax[s];fraction=float(b.mean());cc=np.median(cv[b],axis=0).tolist() if b.any() else np.median(cv,axis=0).tolist()
    cells.setdefault((int(key),int(k)),[]).append({'view':j,'brightnessFraction':fraction,'color':cc,'samples':int(s.sum()),'medianLuma':float(np.median(l0[s]))})
  # Show qualified geometry and luminous pixels, without generated content.
  q.update({'F':fx,'size':[W,H],'sourceRole':'train','supportedPixels':usedPx,'brightPixels':brightPx});rows.append(q)
  vis=rgb.copy();vis[~geo]=(vis[~geo]*.24).astype('u1');vis[geo&bright]=np.clip(vis[geo&bright].astype(float)*.7+np.array([0,80,50]),0,255).astype('u1');proof.paste(Image.fromarray(vis).resize((400,144)),((j%3)*400,(j//3)*158));draw.text(((j%3)*400+3,(j//3)*158+144),q['name']+' '+str(brightPx),fill='white')
  print('1183',j,usedPx,brightPx,flush=True)
selected=[]
for (key,k),obs in cells.items():
 if len(obs)<4:continue
 b=[q for q in obs if q['brightnessFraction']>=.40 and np.mean(q['color'])>.63]
 if len(b)<3 or len(b)/len(obs)<.48:continue
 color=np.array([q['color'] for q in b]);med=np.median(color,0);err=np.abs(color-med).mean(-1)
 if np.median(err)>.10:continue
 f0=faces[key];j,i=divmod(k,f0['nu']);selected.append({'objectId':f0['objectId'],'object':f0['object'],'face':f0['face'],'faceKey':key,'cellU':i,'cellV':j,'observations':len(obs),'brightViews':len(b),'medianBrightColorRGB':med.tolist(),'medianColorSpread':float(np.median(err)),'meanBrightRatio':float(np.mean([q['brightnessFraction'] for q in b]))})
selected.sort(key=lambda q:(q['brightViews'],q['meanBrightRatio']),reverse=True)
selected=selected[:2500]
group={}
for q in selected:group.setdefault(q['object'],[]).append(q)
rank=[{'object':k,'cells':len(v),'independentViewMedian':float(np.median([q['brightViews'] for q in v]))} for k,v in sorted(group.items(),key=lambda kv:len(kv[1]),reverse=True)]
rep={'trainViews':len(rows),'supportedPixelObservations':sum(q['supportedPixels'] for q in rows),'brightPixelObservations':sum(q['brightPixels'] for q in rows),'qualifiedLightCells':len(selected),'objects':len(group),'medianBrightViews':float(np.median([q['brightViews'] for q in selected])) if selected else 0,'rankedObjects':rank,'limits':'Native train dusk color/contrast on projected authored low-bank faces, semantic building and closer stereo occluder gate, ≥3 independent bright views per fixed cell. Not measured true facade or absolute night radiance. Actual heldout render required.'}
(d/'native-low-lights-1183-public.json').write_text(json.dumps(rep,indent=2));(d/'native-low-lights-1183-private.json').write_text(json.dumps({'faces':{str(k):v for k,v in faces.items() if any(q['faceKey']==k for q in selected)},'cells':selected,'views':rows,'cellsizeM':cellsize},indent=2));proof.save(d/'native-low-lights-1183-proof-private.jpg',quality=93);print(json.dumps(rep,indent=2))

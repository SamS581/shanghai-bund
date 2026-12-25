"""Independent original dusk camera silhouette test for proposed crown.

Uses the 1134 exact inferred 6m four-lobed crown and existing measured
footprint, not a new shape fitted to these reserves. Compare corrected
scene z-buffer baseline vs new crown at fixed heldout cameras. No source
colors from reserve used to fit or modify geometry.
"""
import json,numpy as np,cv2,struct,subprocess,math
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter
p=Path('quality-pilot-387');d=p/'north-night-magnolia-1132';s=p/'north-context-1016';j=s/'joint-bank-1091';G=json.load(open(s/'actual-north-context-1029-private.json'));C=json.load(open(j/'geometry-1091-private.json'));V=[q for q in json.load(open(s/'views-1016-private.json')) if q['role']=='holdout'];H,W=V[0]['shape'];F=V[0]['F'];stats=json.load(open(d/'report-1133-public.json'));q=G[85];world=np.asarray(q['V'],'f8')[:,[0,2,1]]*[1,-1,1];top=float(world[:,2].max());b=top-float(stats['approxCrownBandM'])-6.-1.5;pts=np.unique(np.round(world[world[:,2]>top-.05,:2],5),axis=0);center=pts.mean(0);T=pts-center;angle=np.arctan2(T[:,1],T[:,0]);rad=np.linalg.norm(T,axis=1);phase=float(np.angle(np.sum((rad-rad.mean())*np.exp(-4j*angle))))
def cap_z(x):
 th=np.arctan2(x[:,1]-center[1],x[:,0]-center[0]);return top-6*(.5-.5*np.cos(4*th+phase))
nw=world.copy();nw[nw[:,2]>b,2]=b;verts=nw.tolist();faces=[f[:] for f in q['F']];roof=[]
for poly in q['F']:
 vv=world[poly]
 if np.ptp(vv[:,2])<20:continue
 u=vv[vv[:,2]>top-.05]
 if len(u)!=2:continue
 a,c=u[0,:2],u[1,:2];L=np.linalg.norm(c-a)
 if L<.4:continue
 steps=max(4,math.ceil(L/2));xy=np.linspace(a,c,steps+1);zz=cap_z(xy);k=len(verts)
 for xy0,h in zip(xy,zz):verts.extend([(*xy0,b),(*xy0,h)]);roof.append((*xy0,h))
 for m in range(steps):faces.append([k+2*m,k+2*m+2,k+2*m+3,k+2*m+1])
roof=np.unique(np.round(np.asarray(roof),5),axis=0);theta=np.arctan2(roof[:,1]-center[1],roof[:,0]-center[0]);roof=roof[np.argsort(theta)];k=len(verts);verts.extend(roof.tolist());verts.append([*center,top-6-.35]);faces.extend([[k+i,k+(i+1)%len(roof),k+len(roof)] for i in range(len(roof))]);new={'object':q['object'],'V':(np.asarray(verts)[:,[0,2,1]]*[1,1,-1]).tolist(),'F':faces}
def raster(newer):
 tri=[]
 for i,o in enumerate(G):
  o=C.get(str(i),o)
  if i==85 and newer:o=new
  v=np.asarray(o['V'],'f4')
  for face in o['F']:
   for m in range(1,len(face)-1):tri.append((v[face[0]],v[face[m]],v[face[m+1]],i))
 inp=d/('crown-new.in' if newer else 'crown-old.in');out=inp.with_suffix('.out')
 with open(inp,'wb') as f:
  f.write(struct.pack('iiiif',len(tri),len(V),W,H,F))
  for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
  for q in V:f.write(np.array(q['C'],'f4').tobytes()+np.array(q['R'],'f4').tobytes())
 subprocess.run(['/tmp/raster-city-975',str(inp),str(out)],check=True);return out
files=[open(raster(False),'rb'),open(raster(True),'rb')];P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],-1);r=[];proof=Image.new('RGB',(1200,3*340),'#222');dr=ImageDraw.Draw(proof)
for k,q in enumerate(V):
 old,new=[] ,[]
 maps=[]
 for f in files:
  I=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);f.read(W*H*4);maps.append(I)
 A,B=maps;im=np.asarray(Image.open(s/(q['name']+'-private.png')).convert('RGB'));p0=min(P,key=lambda z:np.linalg.norm(np.asarray(z['cameraLocalM'])-q['C']));assert np.linalg.norm(np.asarray(p0['cameraLocalM'])-q['C'])<.1
 ray=rays@np.asarray(q['R']);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);ray=ray@np.asarray(p0['rotationCameraToWorld']);u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi;L0=np.asarray(Image.open(Path('capture/holdout')/(p0['id']+'-labels.png')));lh,lw=L0.shape;L=L0[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];sky=minimum_filter((L==10).astype('u1'),size=3)>0;building=minimum_filter((L==2).astype('u1'),size=3)>0
 union=(A==85)|(B==85);Y,X=np.where(union);assert len(Y)>500;x0,x1=max(0,int(X.min()-16)),min(W,int(X.max()+17));y0,y1=max(0,int(Y.min()-15)),min(H,int(Y.min()+90));roi=(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)
 row={'case':q['name'],'priorSkyFalse':int(((A==85)&sky&roi).sum()),'candidateSkyFalse':int(((B==85)&sky&roi).sum()),'priorBuildingCovered':int(((A==85)&building&roi).sum()),'candidateBuildingCovered':int(((B==85)&building&roi).sum())}
 # Native source sky-color model from reserve sky only for evaluator; exact
 # canopy and unobserved regions not inferred. Compare top-edge curves
 # within frozen common columns and ±15px prior top window.
 rgb=im.astype('f4')/255.;Xn=(xx-W/2)/W;Yn=(yy-H/2)/H;D=np.stack([np.ones_like(Xn),Xn,Yn,Xn*Xn,Xn*Yn,Yn*Yn],-1);sel=sky&(yy<int(Y.min()+50));fit=np.linalg.lstsq(D[sel][::5],rgb[sel][::5],rcond=None)[0];err=np.abs(rgb-D@fit).mean(-1);skyLike=err<.045;e0=[];e1=[]
 for col in range(x0,x1):
  a=np.flatnonzero(A[:,col]==85);c=np.flatnonzero(B[:,col]==85)
  if not len(a) or not len(c):continue
  start=max(0,int(a[0]-12));end=min(H,int(a[0]+15));isBuilding=~skyLike[start:end,col];cand=np.flatnonzero(isBuilding[:-3]&isBuilding[1:-2]&isBuilding[2:-1]&isBuilding[3:])
  if not len(cand):continue
  s0=start+int(cand[0]);e0.append(abs(a[0]-s0));e1.append(abs(c[0]-s0))
 row.update({'nativeRoofCommonColumns':len(e0),'priorNativeRoofMedianPx':float(np.median(e0)) if e0 else None,'candidateNativeRoofMedianPx':float(np.median(e1)) if e1 else None});r.append(row);print(row,flush=True)
 for h,ids in enumerate([None,A,B]):
  rgb=im.copy()
  if ids is not None:
   m=ids==85;ed=m&~(minimum_filter(m.astype('u1'),size=3)>0);rgb[ed]=[255,60,30] if h==1 else [30,250,85]
  pic=Image.fromarray(rgb[y0:y1,x0:x1]);pic.thumbnail((395,310));proof.paste(pic,(400*h,340*k));dr.text((400*h+5,340*k+314),q['name']+' '+['source','old solid','crown candidate'][h],fill='white')
proof.save(d/'crown-reserve-1136-private.jpg',quality=94);rep={'rows':r,'limits':'Three independent native source silhouettes; conservative semantic masks and native color roof edge estimator. Not actual rendered appearance or claimed surveyed crown. Use only to decide whether to test shared-mode geometry.'};(d/'report-1136-public.json').write_text(json.dumps(rep,indent=2))

"""Map-footprint anchored near background buildings, robust stereo-facing
offset check and multi-view dusk facade appearance consensus. All imagery
and texture derivatives remain private. Heights beyond observed samples
are inferred, not survey or historical restoration."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np,json,cv2,xml.etree.ElementTree as ET,warnings
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image
warnings.filterwarnings('ignore',message='All-NaN slice encountered');cv2.setNumThreads(1)
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';O=J/'signal-near-facade-candidate-1653';O.mkdir(exist_ok=True)
G=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84'];root=ET.parse(J/'map/journey-corridor.osm').getroot();nodes={n.get('id'):[(float(n.get('lon'))-G['lon'])*G['metersPerDegLon'],(G['lat']-float(n.get('lat')))*G['metersPerDegLat']]for n in root.findall('node')}
spec={'439877627':('building west of Kaishi; map six storeys',16.5),'1156865542':('Jin Yan building',28.5),'1156865544':('adjacent mapped building south of Bright',39.)}
def polygon(w):
 pts=np.array([nodes[x.get('ref')]for x in w.findall('nd')if x.get('ref')in nodes]);pts=pts[:-1] if np.allclose(pts[0],pts[-1])else pts
 if np.sum(pts[:,0]*np.roll(pts[:,1],-1)-pts[:,1]*np.roll(pts[:,0],-1))<0:pts=pts[::-1]
 return pts
polys={w:polygon(root.find(f"way[@id='{w}']"))for w in spec}
S=np.load(J/'west-full-static-stereo-1586/west-stereo-1586-private.npz');ok=np.isin(S['label'],[2,3]);P=S['xyz'][ok];ref=S['reference'][ok];F=J/'west-full-feature-refine-1559';A=np.load(F/'west-full-corrected-1559-private.npz');C=A['C'];R=A['R'];cam=json.load(open(F/'camera-list-1559-private.json'));maskdir=J/'west-full-masks-1564';files={f.stem:f for fo in (J/'original-panoramas-1497',J/'original-panoramas-1504')for f in fo.glob('*.jpg')}
train=[32,36,40,44,48,52,56,60,64,66,68,70,72,74,76,78,80,82,84,86,88];reserve_data=json.load(open(J/'camera-registration-1505/journey-registered-poses-1505-private.json'));reserve=[87,92,97]
def unit(x):return x/max(1e-8,np.linalg.norm(x))
def signed(q,a,b):
 d=unit(b-a);n=np.array([d[1],-d[0]]);v=q-a;return v@d,v@n,n
def fit_shift(poly):
 N=[];y=[];nr=[];rid=[];details=[]
 for i,(a,b)in enumerate(zip(poly,np.roll(poly,-1,axis=0))):
  u,off,n=signed(P[:,[0,2]],a,b);take=(u>.5)&(u<np.linalg.norm(b-a)-.5)&(abs(off)<3)&(P[:,1]>-5.7)
  for rr in np.unique(ref[take]):
   t=take&(ref==rr)
   if t.sum()<7:continue
   N.append(n);y.append(float(np.median(off[t])));nr.append(int(t.sum()));rid.append(int(rr))
  if take.sum():details.append({'edge':i,'pointCount':int(take.sum()),'heightQuantilesM':np.quantile(P[take,1],[.1,.5,.9,.98]).tolist(),'offsetMedianM':float(np.median(off[take])),'referenceCount':int(len(np.unique(ref[take])))})
 N=np.array(N);y=np.array(y);nr=np.array(nr);rid=np.array(rid)
 if len(N)<5 or np.linalg.matrix_rank(N)<2:return np.zeros(2),{'selected':False,'reason':'Insufficient multi-direction support','edges':details}
 valid=rid%3==1;fit=~valid
 if valid.sum()<2 or fit.sum()<3 or np.linalg.matrix_rank(N[fit])<2:return np.zeros(2),{'selected':False,'reason':'Inadequate separate reference split','edges':details}
 def solve(sel):return least_squares(lambda d:(N[sel]@d-y[sel])*np.sqrt(np.minimum(nr[sel],70)/20),[0.,0.],bounds=(-2.5,2.5),loss='soft_l1',f_scale=.7).x
 d=solve(fit);e0=np.abs(y[valid]);e1=np.abs(N[valid]@d-y[valid]);selected=np.median(e1)<np.median(e0)*.91 and np.linalg.norm(d)<3.;out=solve(np.ones(len(y),bool))if selected else np.zeros(2)
 return out,{'selected':bool(selected),'fitReferenceGroups':int(fit.sum()),'reserveReferenceGroups':int(valid.sum()),'reserveMedianOffsetBeforeM':float(np.median(e0)),'reserveMedianOffsetAfterM':float(np.median(e1)),'selectedHorizontalShiftM':out.tolist(),'edges':details}
fits={w:fit_shift(poly) for w,poly in polys.items()}
for w in polys:polys[w]=polys[w]+fits[w][0]
# Obstacle map polygons (only known adjacent bodies); use conservative
# segment crossing and height, not unrestricted source-photo projection.
obs=[]
tops={'439877626':26.,'1156865543':168.,'440730276':44.,'439877627':16.5,'1156865542':28.5,'1156865544':39.}
for wid,top in tops.items():
 w=root.find(f"way[@id='{wid}']")
 if w is not None:obs.append((wid,polys.get(wid,polygon(w)),top))
def occ(q,c,wid):
 Q=q[..., [0,2]];base=c[[0,2]];d=Q-base;res=np.zeros(q.shape[:-1],bool)
 for sid,poly,top in obs:
  if sid==wid:continue
  for a,b in zip(poly,np.roll(poly,-1,axis=0)):
   v=b-a;w=a-base;den=d[...,0]*v[1]-d[...,1]*v[0];good=abs(den)>1e-8;den=np.where(good,den,1.);t=(w[0]*v[1]-w[1]*v[0])/den;u=(w[0]*d[...,1]-w[1]*d[...,0])/den
   y=c[1]+t*(q[...,1]-c[1]);res|=good&(t>.003)&(t<.97)&(u>=0)&(u<=1)&(y>-6.5)&(y<top)
 return res
def proj(q,c,r,h,w):
 v=(q-c)@r;d=np.linalg.norm(v,axis=-1);x=(np.mod(np.arctan2(v[...,0],-v[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(v[...,1]/np.maximum(d,1e-8),-1,1))/np.pi)*h-.5).astype('f4');return x,y
cache={}
def source(i):
 if i not in cache:
  im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2);ll=cv2.imread(str(maskdir/f'camera-{i:02d}-labels.png'),0);mm=cv2.imread(str(maskdir/f'camera-{i:02d}-static.png'),0)>0;mask=cv2.erode(((np.isin(ll,[2,3]))&mm).astype('u1'),np.ones((3,3),'u1'),iterations=1);cache[i]=(im,mask)
 return cache[i]
def grid(a,b,Ytop,pitch=.115):
 width=max(8,int(np.ceil(np.linalg.norm(b-a)/pitch)));height=max(8,int(np.ceil((Ytop+5.56)/pitch)));u=(np.arange(width)+.5)/width;v=(np.arange(height)+.5)/height;t=a[None,None,:]+u[None,:,None]*(b-a)[None,None,:];q=np.empty((height,width,3),'f4');q[...,0]=t[...,0];q[...,2]=t[...,1];q[...,1]=Ytop-v[:,None]*(Ytop+5.56);return q
def sampled(q,a,b,c,r,img,mask,wid):
 n=np.array([unit(b-a)[1],-unit(b-a)[0]]);dist=np.linalg.norm(c[[0,2]]-(a+b)/2)
 if np.dot(unit(c[[0,2]]-(a+b)/2),n)<.28 or dist>190:return None
 h,w=img.shape[:2];x,y=proj(q,c,r,h,w);cl=cv2.remap(img,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')[...,::-1]/255.;valid=np.ones(cl.shape[:-1],bool)
 if mask is not None:
  mh,mw=mask.shape;x,y=proj(q,c,r,mh,mw);valid=cv2.remap(mask,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 valid&=~occ(q,c,wid);cl[~valid]=np.nan;return cl
verts=[];faces=[];mids=[];uv=[];materials=[];report=[]
def material(name,rgb,atlas=None):
 q={'name':name,'rgb':list(rgb),'roughness':.79}
 if atlas:q['observedAtlas']=atlas
 materials.append(q);return len(materials)-1
def tri(v,m,u):
 j=len(verts);verts.extend(v);faces.append([j,j+1,j+2]);mids.append(m);uv.append(u)
def roof_triangulate(poly):
 idx=list(range(len(poly)));out=[]
 def cross(a,b):return a[0]*b[1]-a[1]*b[0]
 def intri(p,a,b,c):return min(cross(b-a,p-a),cross(c-b,p-b),cross(a-c,p-c))>=-1e-7
 while len(idx)>3:
  found=False
  for j,i in enumerate(idx):
   A0,B0,C0=idx[j-1],i,idx[(j+1)%len(idx)];a,b,c=poly[[A0,B0,C0]]
   if cross(b-a,c-b)<=1e-8:continue
   if any(intri(poly[k],a,b,c)for k in idx if k not in (A0,B0,C0)):continue
   out.append((A0,B0,C0));idx.pop(j);found=True;break
  if not found:break
 if len(idx)==3:out.append(tuple(idx))
 return out
for wid,poly in polys.items():
 name,top=spec[wid];rows=[];roof=material(name+' inferred roof',(.23,.24,.23));total=0;supported=0
 for edge,(a,b)in enumerate(zip(poly,np.roll(poly,-1,axis=0))):
  q=grid(a,b,top);ss=[];indices=[]
  for i in train:
   n0=np.array([unit(b-a)[1],-unit(b-a)[0]]);d0=C[i][[0,2]]-(a+b)/2
   if np.linalg.norm(d0)>190 or np.dot(unit(d0),n0)<.28:continue
   im,ms=source(i);cl=sampled(q,a,b,C[i],R[i],im,ms,wid)
   if cl is not None:ss.append(cl);indices.append(i)
  filename=None;coverage=0;rgb=[.47,.45,.42];valid_count=0;rv=[]
  if ss:
   stack=np.array(ss);med=np.nanmedian(stack,axis=0);dist=np.mean(abs(stack-med[None]),axis=-1);agree=np.isfinite(dist)&(dist<.09);count=agree.sum(0);gate=count>=3;supported+=int(gate.sum());total+=int(gate.size);valid_count=int(gate.sum());coverage=float(gate.mean())
   robust=np.nanmedian(np.where(agree[...,None],stack,np.nan),axis=0);rgb=np.nanmedian(robust[gate],axis=0).tolist()if gate.any()else rgb
   if gate.sum()>50:
    filename=f'{wid}-face-{edge}-dusk-consensus-private.png';out=np.zeros((*gate.shape,4),'u1');out[...,:3]=np.uint8(np.clip(np.nan_to_num(robust),0,1)*255);out[...,3]=np.uint8(gate)*255;Image.fromarray(out).save(O/filename)
    for ri in reserve:
     r=reserve_data[ri];c0=np.array(r['candidateCameraLocalM']);R0=np.array(r['rotationCameraToWorld']);im=cv2.imread(str(files[r['id']]),cv2.IMREAD_REDUCED_COLOR_2)
     cl=sampled(q,a,b,c0,R0,im,None,wid)
     if cl is None:continue
     k=gate&np.isfinite(cl[...,0]);n0=int(k.sum())
     if n0>100:rv.append({'wholeReserveIndex':ri,'eligibleTexels':n0,'consensusRGBMAE':float(np.mean(np.abs(robust[k]-cl[k]))),'flatFaceRGBMAE':float(np.mean(np.abs(np.array(rgb)-cl[k])))})
  m=material(name+f' facade {edge}',np.clip(np.array(rgb)**2.2,.035,.75),filename)
  v=[[a[0],-5.56,a[1]],[b[0],-5.56,b[1]],[b[0],top,b[1]],[a[0],top,a[1]]];tri([v[i]for i in (0,1,2)],m,[[0,0],[1,0],[1,1]]);tri([v[i]for i in (0,2,3)],m,[[0,0],[1,1],[0,1]])
  rows.append({'edge':edge,'trainCameraCount':len(indices),'supportedTexels':valid_count,'supportedFraction':coverage,'reserveAppearance':rv})
 for t in roof_triangulate(poly):
  tri([[poly[i,0],top,poly[i,1]]for i in t],roof,[[0,0],[0,0],[0,0]])
 report.append({'way':wid,'name':name,'mapFootprintXZ':polygon(root.find(f"way[@id='{wid}']")).tolist(),'candidateFootprintXZ':poly.tolist(),'inferredRoofY':top,'horizontalStereoFit':fits[wid][1],'supportedPixels':supported,'possiblePixels':total,'faces':rows})
 np.savez_compressed(O/'near-facades-geometry-private.npz',V=np.array(verts,'f4'),F=np.array(faces,'i4'),M=np.array(mids,'i4'),UV=np.array(uv,'f4'))
 (O/'near-facades-public.json').write_text(json.dumps({'buildings':report,'materials':materials,'limits':'Map footprint candidate and source constrained translation only; inferred roof and facade planes, not surveyed. Raw whole reserve camera registrations not refined, no semantic reserve masking. Source consensus may contain imperfect projection and occlusion. Only 3+ agreeing static training pixels in texture, all other coverage physical fallback.'},indent=2))
 print(wid,supported,total,flush=True)

"""Full-route native TRAIN panorama water radiance spectrum at measured
approximate river plane. Use local metric near/far sampling with native
pixel-resolution qualification and mapped river side, source semantic
mask and dynamic exclusions. Independent TRAIN camera split, no whole
appearance holdouts. Image radiance correlation, not actual wave
height, wavelength, velocity or persistent water texture.
"""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter, minimum_filter
p=Path('quality-pilot-387');o=p/'metric-river-1127'/'route-spectrum-1466';o.mkdir(parents=True,exist_ok=True);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);rail=np.asarray(json.load(open(p/'rail-crest-current-549-private.json')));G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];cv2.setNumThreads(1);water=-5.55
def proj(r,w,h):
 n=np.linalg.norm(r,axis=-1);return((np.arctan2(r[...,0],-r[...,2])/(2*np.pi)%1)*w-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/np.maximum(n,1e-7),-1,1))/np.pi)*h-.5).astype('f4')
def ac(v,m,step,axis):
 dx,dz=axis;vals=[]
 for k in range(1,13):
  r0=max(0,-k*dz);r1=min(v.shape[0],v.shape[0]-k*dz);c0=max(0,-k*dx);c1=min(v.shape[1],v.shape[1]-k*dx);a=(slice(r0,r1),slice(c0,c1));b=(slice(r0+k*dz,r1+k*dz),slice(c0+k*dx,c1+k*dx));mask=m[a]&m[b]
  if mask.sum()<150:break
  x=v[a][mask];y=v[b][mask];x=x-x.mean();y=y-y.mean();z=float(np.mean(x*y)/max(np.sqrt(np.mean(x*x)*np.mean(y*y)),1e-8));vals.append(z)
  if z<=0:break
 return float(step*np.hypot(dx,dz)*(1+sum(max(0,v)for v in vals))),vals
rows=[];examples=[]
for i,q in enumerate(Q):
 C=np.asarray(q['cameraLocalM'],'f4');R=np.asarray(q['rotationCameraToWorld'],'f4');sid=q['id'];lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),'u1'));I=cv2.imread(str(Path('native-route-train')/(sid+'.jpg')));H,W=I.shape[:2];tile=next((t['tile']for t in G['tiles']if t['boundsXZ'][1]<=C[2]<t['boundsXZ'][3]),'outside')
 for label,step,xlo,xhi in [('near',.12,15.,34.),('far',.18,27.,46.)]:
  dx,dz=np.meshgrid(np.arange(xlo,xhi,step,dtype='f4'),np.arange(-9,9,step,dtype='f4'));X=C[0]+dx;Z=C[2]+dz;P=np.stack([X,np.full_like(dx,water),Z],-1);r=(P-C)@R;dist=np.linalg.norm(r,axis=-1);u,v=proj(r,W,H)
  def grad(t,axis,wrap=None):
   a=np.gradient(t,axis=axis)
   if wrap:a=np.where(a>wrap/2,a-wrap,np.where(a<-wrap/2,a+wrap,a))
   return a
  ux,uz=grad(u,1,W),grad(u,0,W);vx,vz=grad(v,1),grad(v,0)
  # Smallest singular value of local source pixel Jacobian protects
  # diagonal direction too (not just source resolution along axes).
  aa=ux*ux+vx*vx;bb=uz*uz+vz*vz;cc=ux*uz+vx*vz;smin=np.sqrt(np.maximum(.5*(aa+bb-np.sqrt((aa-bb)**2+4*cc*cc)),0))
  a,b=proj(r,lab.shape[1],lab.shape[0]);l=cv2.remap(lab,a,b,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(dyn,a,b,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);rgb=cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].astype('f4')/255;gray=rgb@np.array([.2126,.7152,.0722],'f4');# Critical physical line-of-sight check: even if the projected
  # world point lies in the river, source road labels can be foreground
  # paving or stone through occlusion. Iterate ray intersection with
  # mapped curved rail in XZ, require clearance of actual crest.
  t=np.full_like(X,(float(np.interp(C[2],rail[:,0],rail[:,1]))-C[0])/np.maximum(xlo,1.))
  for _ in range(5):
   zcross=C[2]+t*(Z-C[2]);rx=np.interp(zcross,rail[:,0],rail[:,1]);t=(rx-C[0])/np.maximum(X-C[0],.01)
  zcross=C[2]+t*(Z-C[2]);crest=np.interp(zcross,rail[:,0],rail[:,2]);rayheight=C[1]+t*(water-C[1]);clear=(t>0)&(t<1)&(rayheight>crest+.23)
  valid=(l==0)&(dy==0)&(smin>=.9)&(dist<52)&(X>np.interp(Z,rail[:,0],rail[:,1])+2.0)&clear&(gray>.05)&(gray<.85)
  valid=minimum_filter(valid.astype('u1'),size=3)>0
  if valid.sum()<1800:continue
  # Detrend actual moving radiance and normalize local exposure. Avoid
  # interpreting broad city reflections and hull boundaries as ripples.
  vb=gaussian_filter(valid.astype('f4'),.60/step);low=gaussian_filter(gray*valid,.60/step)/np.maximum(vb,.001);ok=valid&(vb>.7);hp=(gray-low)/np.maximum(low,.08);hp=np.clip(hp,-.6,.6)
  if ok.sum()<1500:continue
  acs={};curves={}
  for name,axis in [('cross',(1,0)),('along',(0,1)),('diagPlus',(1,1)),('diagMinus',(-1,1))]:
   acs[name],curves[name]=ac(hp,ok,step,axis)
  gg=gaussian_filter(np.where(ok,hp,0),.60);gz,gx=np.gradient(gg,step,step);m=minimum_filter(ok.astype('u1'),size=5)>0;A=np.cov(np.stack([gx[m],gz[m]]));eig,vec=np.linalg.eigh(A);direction=vec[:,0];theta=float(np.arctan2(direction[1],direction[0])%(np.pi));anis=float(np.sqrt(max(eig[1],1e-8)/max(eig[0],1e-8)))
  rows.append({'cameraOrdinal':i,'stationM':float(C[2]),'tile':tile,'role':'reserve'if i%4==1 else 'fit','rangeBand':label,'metricStepM':step,'validSamples':int(ok.sum()),'nativePixelMinJacobianMedian':float(np.median(smin[ok])),'directionalPositiveCorrelationM':acs,'correlationCurves':curves,'relativeRadianceHighpassRMS':float(np.std(hp[ok])),'medianSourceRGB':np.median(rgb[ok],axis=0).tolist(),'structureMajorAxisRadModuloPi':theta,'structureAnisotropy':anis})
  if i%12==0 and len(examples)<24:
   ex=np.uint8(rgb*255+.5);ex[~ok]=np.uint8(ex[~ok]*.15);examples.append((ex,label,float(C[2]),acs))
 if i%24==0:print('1466',i,len(rows),flush=True)
def aggregate(rs):
 if not rs:return {}
 a=np.array([[r['directionalPositiveCorrelationM'][k]for k in ('cross','along','diagPlus','diagMinus')]for r in rs]);theta=np.array([q['structureMajorAxisRadModuloPi']for q in rs]);an=np.array([q['structureAnisotropy']for q in rs]);v=np.mean(np.exp(2j*theta)*np.minimum(an-1,2));return {'cameraGroups':len(rs),'validSamples':sum(q['validSamples']for q in rs),'medianCorrelationM':dict(zip(('cross','along','diagPlus','diagMinus'),np.median(a,axis=0).tolist())),'medianRelativeRadianceRMS':float(np.median([q['relativeRadianceHighpassRMS']for q in rs])),'medianStructureAnisotropy':float(np.median(an)),'dominantAxisDegModulo180':float(np.rad2deg(np.angle(v)/2)%180),'orientationCoherence':float(abs(v)/max(np.mean(np.minimum(an-1,2)),1e-7))}
S={r:{b:aggregate([q for q in rows if q['role']==r and q['rangeBand']==b])for b in ('near','far')}for r in ('fit','reserve')};rep={'waterPlaneYAssumedM':water,'nativeSourceCamerasTested':len(Q),'sourceRayRailCrestClearanceM':.23,'uniqueQualifiedCameras':len({q['cameraOrdinal']for q in rows}),'groupStats':S,'limits':'World-metric approximate radiance texture from moving water on assumed plane, native Jacobian and source-ray curved rail crest visibility checked. Correlation/anisotropy depends on specular lighting and water motion, not exact height spectrum, period, current, or persistent texture. Independent TRAIN-role source camera reserve, whole appearance holds excluded.'};(o/'route-spectrum-1466-public.json').write_text(json.dumps(rep,indent=2));(o/'camera-spectrum-1466-private.json').write_text(json.dumps(rows,indent=2))
im=Image.new('RGB',(4*240,((len(examples)+3)//4)*260),'#222');g=ImageDraw.Draw(im)
for j,(a,label,z,ac0)in enumerate(examples):
 im.paste(Image.fromarray(a).resize((240,235)),((j%4)*240,(j//4)*260));g.text(((j%4)*240+4,(j//4)*260+237),f'{z:.0f}m {label} | cross {ac0["cross"]:.2f}m',fill='white')
im.save(o/'source-spectrum-1466-private.jpg',quality=93);print(rep,flush=True)

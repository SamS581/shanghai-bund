"""Actual 2026 photographic samples on mapped physical IFC twin
facades: exact mapped horizontal polygon, published heights, no survey
top taper. Night RGB is measured appearance (not PBR albedo).
All entire appearance-reserve cameras excluded from bake. Evaluate
whole reserved photos with fixed geometry and same support region."""
import cv2,numpy as np,json,math,time,xml.etree.ElementTree as ET
from pathlib import Path
from functools import lru_cache
from scipy.signal import find_peaks
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ifc-night-facades-1556';D.mkdir(exist_ok=True);O=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];root=ET.parse(P/'map/journey-corridor.osm').getroot();nodes={q.get('id'):((float(q.get('lon'))-O['lon'])*O['metersPerDegLon'],(O['lat']-float(q.get('lat')))*O['metersPerDegLat'])for q in root.findall('node')}
IDs=['164968674','423304682'];height=[249.9,259.9];base=-3.43
poly=[]
for id in IDs:
 w=next(q for q in root.findall('way')if q.get('id')==id);p=np.array([nodes[q.get('ref')]for q in w.findall('nd')])[:-1];signed=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
 if signed<0:p=p[::-1]
 poly.append(p)
r=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));rc=np.array([945.974,-50.304]);files={f.stem:f for folder in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in folder.glob('*.jpg')};allcam=[q for q in r if q['sequence']=='r2KyS04ZVvRltxAJsOonIe'and q['id'] in files and abs(np.linalg.norm(np.array(q['candidateCameraLocalM'],float)[[0,2]]-rc)-58.75)<4.25];cams=[q for q in allcam if q['role']=='train-candidate'];hold=[q for q in allcam if q['role']=='appearance-reserve'];C=np.array([[q['candidateCameraLocalM'][0],8.67,q['candidateCameraLocalM'][2]]for q in cams],'f4');R=np.array([q['rotationCameraToWorld']for q in cams],'f4')
cv2.setNumThreads(2);start=time.time()
@lru_cache(maxsize=8)
def image(i):
 return cv2.imread(str(files[cams[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2).astype('f4')/255.
def sample(P,i):
 q=(P-C[i])@R[i];d=np.linalg.norm(q,axis=-1);im=image(i);h,w=im.shape[:2];x=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-6),-1,1))/np.pi)*h-.5).astype('f4');return cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def blocked(A,B,other):
 # other tower footprint intersects segment: conservative exclusion.
 d=B-A;block=np.zeros(len(B),bool)
 for a,b in zip(other,np.roll(other,-1,axis=0)):
  e=b-a;k=cross(d,e);v=a-A;good=abs(k)>1e-8;t=cross(v,e)/np.where(good,k,1);u=cross(v,d)/np.where(good,k,1);block|=good&(t>.002)&(t<.998)&(u>=0)&(u<=1)
 return block
faces=[];texlist=[];nearestlist=[];supportlist=[]
for bld,p in enumerate(poly):
 for e,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
  edge=b-a;L=np.linalg.norm(edge);norm=np.array([edge[1],-edge[0]])/L;mid=(a+b)*.5;v=C[:,[0,2]]-mid;dist=np.linalg.norm(v,axis=1);inc=v@norm/dist;good=inc>.18;rank=np.where(good,inc**1.55/np.maximum(dist,1),-1.);order=np.argsort(rank)[::-1]
  # Diversity in camera angle and separation prevents duplicate nearby
  # scans from counting as independent photographic agreement.
  ids=[]
  for i in order:
   if rank[i]<0:break
   if blocked(C[i,[0,2]],mid[None],poly[1-bld])[0]:continue
   if any(np.linalg.norm(C[i]-C[j])<8 for j in ids):continue
   ids.append(int(i))
   if len(ids)>=8:break
  H=int(np.ceil(height[bld]/.3));W=max(2,int(np.ceil(L/.3)));ux=(np.arange(W)+.5)/W;uy=(np.arange(H)+.5)/H;XZ=a+ux[:,None]*edge;y=base+height[bld]*(1-uy);pp=np.stack(np.broadcast_arrays(XZ[None,:,0],y[:,None],XZ[None,:,1]),-1).astype('f4')
  tex=np.zeros((H,W,4),'u1');nearest=np.zeros((H,W,3),'u1');count=np.zeros((H,W),'u1')
  if len(ids)>=3:
   colors=[]
   for i in ids:
    z=sample(pp,i);valid=~blocked(C[i,[0,2]],XZ,poly[1-bld]);valid0=(valid[None,:])&(y[:,None]>base+18.)&(y[:,None]<base+height[bld]-4.0);colors.append(np.where(valid0[...,None],z,np.nan))
   ar=np.stack(colors);med=np.nanmedian(ar,axis=0);delta=np.nanmean(abs(ar-med),axis=-1);agree=np.isfinite(delta)&(delta<.115);count=np.sum(agree,axis=0).astype('u1');ok=count>=3
   # Robust median for support first. Retain high-frequency detail from
   # sharpest agreeing view, with limited blend to median.
   idx=agree.argmax(0);pick=np.take_along_axis(ar,idx[None,:,:,None],axis=0)[0];rgb0=.68*np.nan_to_num(pick)+.32*np.nan_to_num(med);tex[:,:,:3]=np.clip(rgb0*255,0,255).astype('u1');tex[:,:,3]=np.where(ok,255,0).astype('u1');nearest=np.clip(np.nan_to_num(ar[0])*255,0,255).astype('u1')
  file=f'tower-{bld}-face-{e:02d}-private.png';cv2.imwrite(str(D/file),tex)
  texlist.append(tex);nearestlist.append(nearest);supportlist.append(count);faces.append({'tower':bld,'mapWay':IDs[bld],'edgeIndex':e,'startXZ':a.tolist(),'endXZ':b.tolist(),'bottomY':base,'topY':base+height[bld],'atlasWidth':W,'atlasHeight':H,'sourceViews':len(ids),'supportedTexels':int((tex[:,:,3]>0).sum()),'supportedAreaM2':float((tex[:,:,3]>0).mean()*L*height[bld]),'textureFile':file})
  print('face',bld,e,len(ids),faces[-1]['supportedTexels'],round(time.time()-start,1),flush=True)
# Choose up to 10 reserved captures spread across the entire ring;
# sample fixed camera rays at 640x640, compare only visible atlas support.
H0=W0=640;f=W0/2/np.tan(np.deg2rad(50));X0,Y0=np.meshgrid((np.arange(W0)+.5-W0/2)/f,(H0/2-np.arange(H0)-.5)/f);ctr=np.mean(np.r_[poly[0],poly[1]],0);rows=[];proof=[]
for k in np.linspace(0,len(hold)-1,min(10,len(hold))).astype(int):
 q=hold[k];c=np.array([q['candidateCameraLocalM'][0],8.67,q['candidateCameraLocalM'][2]]);rot=np.array(q['rotationCameraToWorld']);fw=np.array([ctr[0],100.,ctr[1]])-c;fw/=np.linalg.norm(fw);rt=np.cross(fw,[0,1,0]);rt/=np.linalg.norm(rt);up=np.cross(rt,fw);ray=fw+X0[...,None]*rt+Y0[...,None]*up;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);res=ray@rot;src=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_2);hhh,www=src.shape[:2];x=(np.mod(np.arctan2(res[...,0],-res[...,2]),2*np.pi)*www/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(res[...,1],-1,1))/np.pi)*hhh-.5).astype('f4');ref=cv2.remap(src,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255.
 tmin=np.full((H0,W0),np.inf,'f4');Fid=np.full((H0,W0),-1,'i2');u0=np.zeros((H0,W0),'f4');v0=np.zeros_like(u0)
 for i,z in enumerate(faces):
  a=np.array(z['startXZ']);b=np.array(z['endXZ']);e=b-a;d=ray[...,[0,2]];rm=c[[0,2]];den=cross(d,e);ok=abs(den)>1e-7;t=cross(a-rm,e)/np.where(ok,den,1);u=cross(a-rm,d)/np.where(ok,den,1);h0=c[1]+ray[...,1]*t;v=(z['topY']-h0)/(z['topY']-z['bottomY']);ok&=(t>0)&(t<tmin)&(u>0)&(u<1)&(v>0)&(v<1);tmin[ok]=t[ok];Fid[ok]=i;u0[ok]=u[ok];v0[ok]=v[ok]
 actual=np.zeros_like(ref);near0=np.zeros_like(ref);valid=np.zeros((H0,W0),bool)
 for i,tx in enumerate(texlist):
  ok=Fid==i
  if not ok.any():continue
  h,w=tx.shape[:2];u=(u0[ok]*w-.5).astype('f4');v=(v0[ok]*h-.5).astype('f4');bgr=cv2.remap(tx,u[None],v[None],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)[0];n0=cv2.remap(nearestlist[i],u[None],v[None],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)[0];actual[ok]=bgr[:,:3]/255;near0[ok]=n0/255;valid[ok]=bgr[:,3]>0
 # Erode support to avoid silhouetted unknowns; no source reserve
 # color influences baking. Baseline constant gray is explicitly weak.
 valid=cv2.erode(valid.astype('u1'),np.ones((3,3),'u1'))>0;n=int(valid.sum())
 if n:
  # nearest-source and candidate compared on identical predefined support
  e=float(abs(actual-ref)[valid].mean());en=float(abs(near0-ref)[valid].mean());rows.append({'holdoutIndex':int(k),'supportedPixels':n,'atlasMAE':e,'nearestMAE':en,'allProjectedTowerPixels':int((Fid>=0).sum())})
  actual[~valid]=.12;near0[~valid]=.12
  if len(proof)<3:proof.append((k,ref,near0,actual))
 print('holdout',rows[-1] if n else {'holdout':k,'support':0},flush=True)
rep={'towers':[{'mapWay':i,'knownHeightM':h,'footprintXZ':p.tolist()}for i,h,p in zip(IDs,height,poly)],'sources':['https://pcparch.com/work/shanghai-ifc','https://www.skyscrapercenter.com/building/shanghai-ifc/763','https://www.skyscrapercenter.com/building/shanghai-ifc-south-tower/867','https://www.openstreetmap.org/way/164968674','https://www.openstreetmap.org/way/423304682'],'trainCameraPool':len(cams),'wholeReserveCameraPool':len(hold),'supportedTexels':sum(z['supportedTexels'] for z in faces),'supportedFacadeAreaM2':sum(z['supportedAreaM2']for z in faces),'texelPitchApproxM':.3,'faces':faces,'reservedRows':rows,'meanAtlasMAE':float(np.mean([q['atlasMAE']for q in rows]))if rows else None,'meanNearestMAE':float(np.mean([q['nearestMAE']for q in rows]))if rows else None,'limits':'Fixed mapped vertical surfaces, actual roof bevel/taper not recovered; source nighttime radiance RGB not physical albedo; road/plaza reflections, dynamic displays, angle-dependent glass not separately modeled. Visibility gate conservative. Compare on supported geometry, not full scene or photoreal guarantee.'}
(D/'ifc-night-1556-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k not in ['faces','reservedRows','towers']},flush=True)
if proof:
 I=Image.new('RGB',(W0*3,(H0+24)*len(proof)));dr=ImageDraw.Draw(I)
 for r0,(k,ref,n0,a0) in enumerate(proof):
  for col,(im,label) in enumerate([(ref,'Wholly reserved 2026 photograph'),(n0,'Nearest training source'),(a0,'Physical fixed-facade atlas')]):
   I.paste(Image.fromarray((im[:,:,::-1]*255).clip(0,255).astype('u1')),(col*W0,r0*(H0+24)+24));dr.text((col*W0+5,r0*(H0+24)+5),f'{k}: {label}',fill='white')
 I.thumbnail((1350,1350));I.save(D/'ifc-holdout-proof-private.jpg',quality=92)

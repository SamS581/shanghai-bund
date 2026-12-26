"""Direct wider promenade stone joint measurements from calibrated native
7680 x 3840 training panoramas across the full 495.8 m route. No multi-photo
atlas averaging before line detection. Map to existing metric pavement
surface, semantic pavement/person masks. Hough line families are candidates;
separate camera-level geometry validation required before physical material."""
import json,numpy as np,cv2,sys
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');o=p/'route-native-joints-1399/wide-1411';o.mkdir(parents=True,exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def project(r,w,h):
 n=np.linalg.norm(r,axis=-1)
 return ((np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/np.maximum(n,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
step=.015;rows=[];allseg=[];pilot=True;wide=np.load(p/'wide-edge-crowd-1180/wide-occupancy-1180-private.npz')
# Two actual distinct cameras per geographic tile in pilot. For complete
# run all training panoramas. Whole appearance reserves are never read.
if pilot:
 sel=[]
 for t in G['tiles']:
  lo,hi=t['boundsXZ'][1::2];q=[x for x in Q if lo<=x['cameraLocalM'][2]<hi]
  if len(q)>=2:sel.extend([q[len(q)//3],q[2*len(q)//3]])
 Q=sorted({q['id']:q for q in sel}.values(),key=lambda q:q['cameraLocalM'][2])
proof=Image.new('RGB',(4*360,((len(Q)+3)//4)*390),'#202020') if pilot else None;draw=ImageDraw.Draw(proof) if pilot else None
for i,q in enumerate(Q):
 id=q['id'];path=Path('native-route-train')/(id+'.jpg')
 if not path.exists():continue
 C=np.asarray(q['cameraLocalM'],'f4');z=C[2];cx=float(np.interp(z,E[:,0],E[:,1]));x0=cx-10.5;z0=z-6.0;W,H=1400,800
 X,Z=np.meshgrid(x0+(np.arange(W,dtype='f4')+.5)*step,z0+(np.arange(H,dtype='f4')+.5)*step);P=np.stack([X,gy(X,Z),Z],-1).astype('f4');delta=P-C;dist=np.linalg.norm(delta,axis=-1);inc=np.maximum(0,-delta[...,1]/np.maximum(dist,1e-5));ray=delta@np.asarray(q['rotationCameraToWorld'],'f4');g0=np.interp(Z,E[:,0],E[:,1]);lo=g0+np.interp(Z,E[:,0],E[:,2]);hi=g0+np.interp(Z,E[:,0],E[:,3]);left=np.interp(Z,wide['Z'],wide['L']);right=np.interp(Z,wide['Z'],wide['U']);corr=(X>=left+.35)&(X<=right-.35)&((X<lo-.6)|(X>hi+.6))&(Z>=E[0,0])&(Z<=E[-1,0])
 L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));u,v=project(ray,L.shape[1],L.shape[0]);lab=cv2.remap(L,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(cv2.dilate(np.uint8((L>=11)&(L<=18)),np.ones((9,9),'u1')),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 I=cv2.imread(str(path));u,v=project(ray,I.shape[1],I.shape[0]);rgb=cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY).astype('f4')/255
 valid=np.isin(lab,[0,1])&(dyn==0)&(dist<10)&(inc>.30)&corr&(gray>.12)&(gray<.80);valid=cv2.erode(valid.astype('u1'),np.ones((9,9),'u1'))>0
 if valid.sum()<5000:continue
 narrow=cv2.GaussianBlur(gray,(0,0),.65);broad=cv2.GaussianBlur(gray,(0,0),2.5);sig=broad-narrow
 threshold=max(.008,float(np.quantile(sig[valid],.91)));binary=(valid&(sig>threshold)).astype('u1')*255
 lines=cv2.HoughLinesP(binary,1,np.pi/1440,27,minLineLength=int(.48/step),maxLineGap=int(.10/step));S=[]
 if lines is not None:
  for l in lines[:,0]:
   a,b,c,e=map(int,l);dx=c-a;dz=e-b;length=np.hypot(dx,dz)*step
   if not .48<length<6.5:continue
   n=max(8,int(length/.06));xx=np.rint(np.linspace(a,c,n)).astype(int);yy=np.rint(np.linspace(b,e,n)).astype(int)
   if valid[yy,xx].mean()<.98:continue
   theta=np.arctan2(dz,dx);nx=-np.sin(theta);ny=np.cos(theta)
   # Narrow symmetric line test: subtract median center from both 6 cm
   # flanks; reject a one-sided wide dark stripe or shadow boundary.
   sides=[] 
   for sign in [-1,1]:
    ax=np.rint(xx+sign*4*nx).astype(int).clip(0,W-1);ay=np.rint(yy+sign*4*ny).astype(int).clip(0,H-1)
    if valid[ay,ax].mean()<.9:break
    sides.append(float(np.median(gray[ay,ax])))
   if len(sides)!=2:continue
   center=float(np.median(gray[yy,xx]));contrast=min(sides)-center
   if contrast<.011 or abs(sides[0]-sides[1])>.045:continue
   endpoints=np.array([[x0+(a+.5)*step,z0+(b+.5)*step],[x0+(c+.5)*step,z0+(e+.5)*step]])
   S.append((l,endpoints,length,float(theta),contrast))
 if not S:continue
 angles=np.array([x[3] for x in S]);w=np.array([x[2]*min(.12,x[4]) for x in S]);a=np.linspace(-np.pi/4,np.pi/4,361);score=np.sum(w[:,None]*np.exp(-((np.angle(np.exp(4j*(angles[:,None]-a[None,:])))/4)/.078)**2),axis=0);theta=float(a[np.argmax(score)]);keep=abs(np.angle(np.exp(4j*(angles-theta)))/4)<.105;tile=next((t['tile'] for t in G['tiles'] if t['boundsXZ'][1]<=z<t['boundsXZ'][3]),'endpoint')
 row={'camera':id,'stationM':float(z),'tile':tile,'validGroundM2':float(valid.sum()*step*step),'candidateSegments':len(S),'orthogonalFamilySegments':int(keep.sum()),'orientationDegModulo90':float(np.degrees(theta)),'familyWeightedFraction':float(w[keep].sum()/w.sum())};rows.append(row);print(row,flush=True)
 for j,ss in enumerate(S):
  if not keep[j]:continue
  allseg.append({'camera':id,'stationM':float(z),'tile':tile,'endpointsXZ':ss[1].tolist(),'lengthM':ss[2],'theta':ss[3],'contrast':ss[4]})
 if pilot:
  im=rgb[...,::-1].copy();im[~valid]=np.uint8(im[~valid]*.24)
  for j,ss in enumerate(S):
   if keep[j]:cv2.line(im,tuple(ss[0][:2]),tuple(ss[0][2:]),(75,245,100),2,cv2.LINE_AA)
  I=Image.fromarray(im);I.thumbnail((360,360));xx=i%4*360;yy=i//4*390;proof.paste(I,(xx,yy));draw.text((xx+3,yy+364),f'{tile} z={z:.1f}m: {int(keep.sum())} lines',fill='white')
suffix='wide';(o/f'segments-1399-{suffix}-private.json').write_text(json.dumps(allseg));(o/f'segments-1399-{suffix}-public.json').write_text(json.dumps({'testedCameras':len(Q),'usableCameras':len(rows),'detectedLineFamilySegments':len(allseg),'rows':rows,'limits':'Direct individual native train panorama orthorectified to modeled ground, with semantic static pavement mask, symmetric narrow line gate, orthogonal orientation. Actual source geometry approximate. No appearance reserve source, line placement not selected.'},indent=2))
if pilot:proof.save(o/'wide-proof-1411-private.jpg',quality=92)

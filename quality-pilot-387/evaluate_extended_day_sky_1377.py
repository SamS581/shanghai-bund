"""Independent fixed sky-only map projection diagnostic against old
public reserves and the newly reserved south photo. No actual new renderer
or fitting; unchanged geometry/lighting. Actual reserve and walking test
is required before selecting source sky candidate."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104';o=d/'extended-native-sky-1375';q=d/'day-coverage-1342/promenade-original-1348/native-towers-1363';old=np.asarray(Image.open(d/'native-day-sky-1324/native-cloud-detail-1325.png').convert('RGB'),'f4')/255;new=np.asarray(Image.open(o/'extended-day-sky-1375.png').convert('RGB'),'f4')/255;support=np.asarray(Image.open(o/'new-support-1375.png').convert('L'),'f4')/255;W,H=768,576;Y,X=np.mgrid[:H,:W];V=json.load(open('private-day-holdout/manifest.json'))['views'];F=json.load(open(p/'day-pose-1138/poses-1138-private.json'));rows=[];proof=Image.new('RGB',(1536,3*410),'#222');dr=ImageDraw.Draw(proof)
for j,i in enumerate([0,3,2]):
 if i!=2:
  t=V[i];assert t['role']=='holdout';k=np.asarray(t['K'],'f8').copy();k[0]*=W/t['size'][0];k[1]*=H/t['size'][1];qw,qx,qy,qz=F[str(i)]['quatWXYZ'];R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix();I=np.asarray(Image.open(Path('private-day-holdout/holdout/images')/t['name']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS),'f4')/255;K=[k[0,0],k[1,1],k[0,2],k[1,2]];label=f'old-public-{i}'
  poly=[(0,0),(768,0),(768,26),(700,34),(650,210),(290,210),(230,130),(0,60)] if i==0 else [(0,0),(768,0),(768,89),(662,93),(585,158),(380,180),(0,200)]
 else:
  t=json.load(open(q/'south-held-02-pose-1363-private.json'));assert t['appearanceReserve'];R=np.asarray(t['rotationWorldToCamera']);K=np.asarray(t['intrinsicsNormalized'])*[W,H,W,H];I=np.asarray(Image.open(q/'south-held-02-ref-private.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS),'f4')/255;label='new-south-reserve-2';poly=[(0,0),(768,0),(768,65),(673,75),(580,160),(400,170),(300,143),(205,142),(0,185)]
 m=Image.new('L',(W,H));g=ImageDraw.Draw(m);g.polygon(poly,fill=255);lum=I@np.array([.2126,.7152,.0722]);mask=(np.asarray(m)>0)&(lum>.60)&(I.max(-1)-I.min(-1)<.18);mask=cv2.erode(mask.astype('u1'),np.ones((5,5),'u1'))>0;fx,fy,cx,cy=K;ray=np.stack([(X+.5-cx)/fx,(Y+.5-cy)/fy,np.ones((H,W))],-1)@R;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);u=(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi))%1.;v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
 def sample(a):h,w=a.shape[:2];return cv2.remap(a,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 A=sample(old);B=sample(new);supp=sample(support)>.10;tt=mask&supp;row={'case':label,'fixedSkyPixels':int(mask.sum()),'newSupportedPixels':int(tt.sum())}
 for key,k in [('all fixed sky',mask),('new supported sky',tt)]:
  if k.sum()<100:continue
  a,b=[float(abs(z[k]-I[k]).mean()) for z in (A,B)];row[key]={'oldMAE':a,'newMAE':b,'reductionPct':100*(1-b/max(a,1e-8))}
 rows.append(row);print(row,flush=True)
 for k,(z,lab) in enumerate([(I,'actual source'),(A,'prior camera sky'),(B,'extended direction map')]):
  c=np.where(mask[...,None],z,0);im=Image.fromarray(np.uint8(np.clip(c,0,1)*255));im.thumbnail((512,384));proof.paste(im,(k*512,j*410));dr.text((k*512+4,j*410+386),label+' '+lab,fill='white')
proof.save(o/'diagnostic-1377-private.jpg',quality=94);(o/'diagnostic-1377-public.json').write_text(json.dumps({'rows':rows,'limits':'Map-level ray/color diagnostic only, not actual Blender render. Source appearance reserve colors never entered fitting or map construction. Conservative sky-only masks; south reference geometrically registered.'},indent=2))

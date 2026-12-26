"""Training-only world angular sky map diagnostic against two wholly
withheld public day photos. Prior 1138 pose registration uses fixture
geometry, not color. This is map-level projection, not actual renderer.
Freeze conservative sky regions before comparing both maps."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/native-day-sky-1324';q=Path('release382/Full-scene');m=json.load(open(q/'scene-manifest.json'));old=np.asarray(Image.open(q/m['environment']['overcastDaySky']['file']).convert('RGB'),'f4')/255;new=np.asarray(Image.open(d/'native-cloud-detail-1325.png').convert('RGB'),'f4')/255;support=np.asarray(Image.open(d/'observed-sky-support-1324.png'),'f4')/255;Q=json.load(open('private-day-holdout/manifest.json'))['views'];fix=json.load(open(p/'day-pose-1138/poses-1138-private.json'));rows=[];proof=Image.new('RGB',(1500,800),'#222');dr=ImageDraw.Draw(proof)
P={0:[[0,0],[511,0],[511,24],[475,28],[470,120],[160,130],[120,100],[0,53]],3:[[0,0],[511,0],[511,70],[350,70],[315,75],[285,115],[100,115],[0,61]]}
for j,i in enumerate([0,3]):
 a=Q[i];assert a['role']=='holdout' and a['provenance']=='public';raw=Image.open(Path('private-day-holdout/holdout/images')/a['name']).convert('RGB');W,H=768,576;ref=np.asarray(raw.resize((W,H),Image.Resampling.LANCZOS),'f4')/255;K=np.array(a['K']);K[:2]*=.5;w,x,y,z=fix[str(i)]['quatWXYZ'];R=Rotation.from_quat([x,y,z,w]).as_matrix();Y,X=np.mgrid[:H,:W];ray=np.stack([(X+.5-K[0,2])/K[0,0],(Y+.5-K[1,2])/K[1,1],np.ones_like(X)],-1)@R;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
 M=np.zeros((H,W),'u1');cv2.fillPoly(M,[np.rint(np.array(P[i])*[W/512,H/384]).astype('i4')],1);lum=ref@np.array([.2126,.7152,.0722]);mask=(M>0)&(lum>.60)&(ref.max(-1)-ref.min(-1)<.18)&(ray[...,1]>.02);mask=cv2.erode(mask.astype('u1'),np.ones((9,9),'u1'))>0
 def remap(im):
  h,w=im.shape[:2];return cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 A=remap(old);B=remap(new);S=remap(support)>.05;strong=mask&S
 row={'sourceIndex':i,'allSkyPixels':int(mask.sum()),'nativeSupportedSkyPixels':int(strong.sum()),'regions':{}}
 for name,mm in [('wholeFixedSky',mask),('sourceSupportedSky',strong)]:
  if mm.sum()<50:continue
  err=[float(abs(x[mm]-ref[mm]).mean()) for x in [A,B]];row['regions'][name]={'priorMapMAE':err[0],'candidateMapMAE':err[1],'relativeImprovementPct':100*(1-err[1]/max(err[0],1e-8))}
 rows.append(row);print(row,flush=True)
 for k,c in enumerate([ref,A,B]):
  # Show sky region only and preserve exact spatial projection.
  im=(np.clip(c,0,1)*255).astype('u1');im[~mask]=[40,40,40];pic=Image.fromarray(im);pic.thumbnail((500,375));proof.paste(pic,(k*500,j*400));dr.text((k*500+3,j*400+378),f'held {i} '+['source photo sky','prior sky map','native candidate sky map'][k],fill='white')
proof.save(d/'diagnostic-1325-private.jpg',quality=94);(d/'evaluation-1325-public.json').write_text(json.dumps({'rows':rows,'limits':'Direct camera-ray environment mapping only; separate actual Blender sky orientation, exposure and visible render required. All source colors withheld from sky fit.'},indent=2))

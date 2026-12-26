"""Source-grounded wayfinding panels discovered during the neutral
vegetation-axis audit. Actual static illuminated directories, not trees.
Prepare close metric perspective source crops from original panoramas,
2 geometry reserve / multiple FIT cameras per distinct candidate. No
whole-photo appearance reserve. No private source media committed.
"""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');s=p/'route-trunks-1423';o=p/'wayfinding-1425';o.mkdir(exist_ok=True);R=json.load(open(s/'trunks-1423-private.json'));D=np.load(s/'neutral-vegetation-points-1423-private.npz');P=D['points'];H=D['height'];I=D['camera'];Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];tree=cKDTree(P[:,[0,2]]);cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
W=768;FOV=30;f=W/(2*np.tan(np.deg2rad(FOV/2)));Y,X=np.mgrid[:W,:W];rows=[]
for j in [3,5,33]:
 q=R[j-1];base=np.asarray(q['baseXZ']);slope=np.asarray(q['slopeXZPerHeight']);h0,h1=q['observedHeightIntervalM'];n=np.asarray(tree.query_ball_point(base+slope*(h0+h1)*.5,.80),'i4');dist=np.linalg.norm(P[n][:,[0,2]]-(base+H[n,None]*slope),axis=1);n=n[(H[n]>=h0-.1)&(H[n]<=h1+.1)&(dist<q['radiusM']+.20)];cams,cnt=np.unique(I[n],return_counts=True);chosen=[]
 for reserve,count in [(False,4),(True,2)]:
  eligible=[]
  for idx,c in zip(cams,cnt):
   if (idx%4==1)!=reserve:continue
   C=np.asarray(Q[idx]['cameraLocalM']);dist=np.linalg.norm(C[[0,2]]-base)
   if not 4<dist<22:continue
   eligible.append((float(c/(dist+2)**.5),int(idx)))
  for score,i in sorted(eligible,reverse=True):
   if any(abs(Q[i]['cameraLocalM'][2]-Q[k]['cameraLocalM'][2])<2.5 for k in chosen):continue
   chosen.append(i)
   if len([k for k in chosen if (k%4==1)==reserve])>=count:break
 proof=Image.new('RGB',(3*W,2*(W+33)),'#222');g=ImageDraw.Draw(proof)
 for k,i in enumerate(chosen):
  cam=Q[i];C=np.asarray(cam['cameraLocalM']);target=np.array([base[0],gy(base[0],base[1])+1.35,base[1]]);fw=target-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R0=np.stack([right,down,fw]);ray=np.stack([(X+.5-W/2)/f,(Y+.5-W/2)/f,np.ones_like(X)],-1)@R0@np.asarray(cam['rotationCameraToWorld']);norm=np.linalg.norm(ray,axis=-1);u=((np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi)%1)*7680-.5).astype('f4');v=((.5-np.arcsin(np.clip(ray[...,1]/norm,-1,1))/np.pi)*3840-.5).astype('f4');src=cv2.imread(str(Path('native-route-train')/(cam['id']+'.jpg')));assert src.shape[:2]==(3840,7680);rgb=cv2.remap(src,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1];key=f'panel-{j:02d}-v{k+1}';a=Image.fromarray(rgb);a.save(o/(key+'-private.jpg'),quality=96);x=k%3*W;y=k//3*(W+33);proof.paste(a,(x,y));role='geometry-reserve' if i%4==1 else 'fit';g.text((x+4,y+W+5),f'{key} | {role} station {C[2]:.1f}m | native source crop',fill='white');rows.append({'case':key,'candidateAxis':j,'cameraRole':role,'sourceRole':'train','sourceId':cam['id'],'cameraWorldM':C.tolist(),'RworldToCamera':R0.tolist(),'focalPx':f,'resolution':[W,W]})
 proof.save(o/(f'panel-{j:02d}-contact-private.jpg'),quality=94);print(j,len(chosen),flush=True)
(o/'cases-1425-private.json').write_text(json.dumps(rows,indent=2));(o/'source-summary-1425-public.json').write_text(json.dumps({'distinctDirectoryCandidateAxes':[3,5,33],'nativeSourceCrops':len(rows),'fitCrops':sum(q['cameraRole']=='fit' for q in rows),'geometryReservedCrops':sum(q['cameraRole']=='geometry-reserve' for q in rows),'limits':'Actual native photographs of potential illuminated wayfinding fixtures. Need matched corner triangulation, independent reserve check, scene duplicate audit and actual render before insertion.'},indent=2))

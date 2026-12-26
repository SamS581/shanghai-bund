"""Frozen actual whole-panorama appearance reserves for the two
qualified static directories. Choose nearest facing camera by geometry
before any candidate render; source semantic mask excludes moving
objects. Fixed panel/context region. Source and masks private.
"""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/wayfinding-1425');o=p/'appearance-reserve-1432';o.mkdir(exist_ok=True);Q=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];G=[q for q in json.load(open(p/'planes-1429/wayfinding-planes-1429-private.json')) if q['qualifiedTopPlane'] and q['candidateAxis'] in (3,33)];W,H=768,576;f=W/(2*np.tan(np.deg2rad(55/2)));Y,X=np.mgrid[:H,:W];cv2.setNumThreads(1);rows=[];proof=Image.new('RGB',(2*W,2*(H+25)),'#222');dr=ImageDraw.Draw(proof)
def project(v,w,h):
 n=np.linalg.norm(v,axis=-1);return ((np.arctan2(v[...,0],-v[...,2])/(2*np.pi)%1)*w-.5).astype('f4'),((.5-np.arcsin(np.clip(v[...,1]/np.maximum(n,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
for i,p0 in enumerate(G):
 P=np.asarray(p0['cornersWorldM']);C0=P.mean(0);N=np.asarray(p0['normalWorld']);eligible=[]
 for q in Q:
  C=np.asarray(q['cameraLocalM']);d=np.linalg.norm(C-C0);cos=N@(C-C0)/d
  if d<24 and d>3 and cos>.35:eligible.append((d/max(cos,.45)**.35,q))
 eligible.sort(key=lambda t:t[0]);chosen=[]
 for _,q in eligible:
  if any(abs(q['cameraLocalM'][2]-r['cameraLocalM'][2])<3 for r in chosen):continue
  chosen.append(q)
  if len(chosen)>=2:break
 for j,q in enumerate(chosen):
  C=np.asarray(q['cameraLocalM']);fw=C0-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);ray=np.stack([(X+.5-W/2)/f,(Y+.5-H/2)/f,np.ones_like(X)],-1)@R;src=ray@np.asarray(q['rotationCameraToWorld']);im=cv2.imread(str(Path('native-route-holdout')/(q['id']+'.jpg')));u,v=project(src,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1];L=np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));u,v=project(src,L.shape[1],L.shape[0]);lab=cv2.remap(L,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  pc=(P-C)@R.T;uv=(pc[:,:2]/pc[:,2:]*f+[W/2,H/2]).astype('i4');region=np.zeros((H,W),'u1');cv2.fillConvexPoly(region,uv,1);static=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),'u1'))==0;mask=(region>0)&static;context=(cv2.dilate(region,np.ones((31,31),'u1'))>0)&static
  key=f"directory-{p0['candidateAxis']:02d}-reserve-{j+1}";Image.fromarray(rgb).save(o/(key+'-ref-private.png'));Image.fromarray(mask.astype('u1')*255).save(o/(key+'-panel-mask.png'));Image.fromarray(context.astype('u1')*255).save(o/(key+'-context-mask.png'));rows.append({'case':key,'candidateAxis':p0['candidateAxis'],'sourceRole':'holdout','sourceId':q['id'],'cameraWorldM':C.tolist(),'RworldToCamera':R.tolist(),'resolution':[W,H],'intrinsics':[f,f,W/2,H/2],'fixedPanelPixels':int(mask.sum()),'fixedContextPixels':int(context.sum()),'sourceStationM':float(C[2])})
  a=rgb.copy();a[~context]=(a[~context]*.40).astype('u1');proof.paste(Image.fromarray(a),(j*W,i*(H+25)));dr.text((j*W+5,i*(H+25)+H+4),key+' fixed source static masks',fill='white');print(rows[-1],flush=True)
(o/'cases-1432-private.json').write_text(json.dumps(rows,indent=2));(o/'holdout-1432-public.json').write_text(json.dumps({'fixedCases':[{k:v for k,v in q.items() if k not in ('sourceId','cameraWorldM','RworldToCamera','intrinsics')}for q in rows],'limits':'Whole source panorama excluded from all fixture geometry and texture fitting. Fixed projected panel envelope and semantic exclusion of moving objects. This is source-only preparation, not render.'},indent=2));proof.save(o/'fixed-directory-masks-1432-private.jpg',quality=92)

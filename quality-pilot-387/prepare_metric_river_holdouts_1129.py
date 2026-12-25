"""Freeze three original independent east-facing water benchmarks.
Reference RGB/semantic masks only for evaluation, no fitting or material
parameter selection. Exact source pose; near river water ROI from ray-plane
intersection and conservative native label. Moving ripples are not identical.
"""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter
p=Path('quality-pilot-387');out=p/'metric-river-1127/holdout-1129';out.mkdir(exist_ok=True);cv2.setNumThreads(1)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];W,H=768,512;F=W/(2*math.tan(math.radians(78)/2));yy,xx=np.mgrid[:H,:W];ray=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],-1);fw=np.array([1.,-.17,0.]);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0.,1.,0.]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);world=ray@R;rows=[];proof=Image.new('RGB',(768*2,3*530),'#222');dr=ImageDraw.Draw(proof)
for j,z in enumerate([-165.,65.,245.]):
 q=min(poses,key=lambda a:abs(a['cameraLocalM'][2]-z));C=np.asarray(q['cameraLocalM'],'f8');sr=world@np.asarray(q['rotationCameraToWorld']);sr/=np.linalg.norm(sr,axis=-1,keepdims=True);u=np.mod(np.arctan2(sr[...,0],-sr[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(sr[...,1],-1,1))/np.pi;sid=q['id'];A=np.asarray(Image.open(Path('native-route-holdout')/(sid+'.jpg')).convert('RGB'));h,w=A.shape[:2];rgb=cv2.remap(A,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);L=np.asarray(Image.open(Path('capture/holdout')/(sid+'-labels.png')));lh,lw=L.shape;label=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw]
 t=(-5.55-C[1])/np.minimum(world[...,1],-1e-5);P=C+world*t[...,None];mask=(label==0)&(world[...,1]<-.025)&(P[...,0]>C[0]+25)&(P[...,0]<C[0]+170)&(np.abs(P[...,2]-C[2])<140);mask=minimum_filter(mask.astype('u1'),size=5)>0;name=f'water-held-{j}';Image.fromarray(rgb).save(out/(name+'-private.png'));Image.fromarray(mask.astype('u1')*255).save(out/(name+'-mask-private.png'))
 check=rgb.copy();check[~mask]=(check[~mask]*.25).astype('u1');proof.paste(Image.fromarray(rgb),(0,j*530));proof.paste(Image.fromarray(check),(768,j*530));dr.text((3,j*530+514),name+' reserved source',fill='white');dr.text((771,j*530+514),f'{int(mask.sum())} fixed water pixels',fill='white')
 rows.append({'name':name,'C':C.tolist(),'R':R.tolist(),'F':F,'shape':[H,W],'role':'holdout','waterPixels':int(mask.sum())})
proof.save(out/'proof-1129-private.jpg',quality=93);(out/'views-1129-private.json').write_text(json.dumps(rows,indent=2));(out/'report-1129-public.json').write_text(json.dumps({'holdoutCameras':len(rows),'fixedWaterPixels':[r['waterPixels'] for r in rows],'limits':'Original cameras reserved and not used by wave candidate. Fixed conservative source region, dynamic source ripples need not match individual pixels.'},indent=2));print([(q['name'],q['waterPixels']) for q in rows])

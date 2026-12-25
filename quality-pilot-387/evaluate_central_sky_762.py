"""Evaluate actual Cycles/OIDN same geometry, same-camera local sky.
Fixed reference-only semantic sky mask; no reference colors used to fit."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/white-facade-holdouts-716');cases=json.load(open(p/'cases-private.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};rows=[];out=Image.new('RGB',(512*3,537*3),(26,26,26));dr=ImageDraw.Draw(out)
for i,q in enumerate(cases):
 k=q['key'];R=np.array(q['rotationWorldToCamera']);cam=np.array(poses[q['sourceId']]['rotationCameraToWorld']);f=.5/np.tan(np.deg2rad(q['fov']/2));x,y=np.meshgrid(np.arange(512)+.5,np.arange(512)+.5);d=np.stack([(x/512-.5)/f,(y/512-.5)/f,np.ones((512,512))],-1);d/=np.linalg.norm(d,axis=-1,keepdims=True);D=d@R@cam;U=np.arctan2(D[...,0],-D[...,2])%(2*np.pi)/(2*np.pi);V=.5-np.arcsin(np.clip(D[...,1],-1,1))/np.pi
 L=np.array(Image.open(Path('capture/holdout')/(q['sourceId']+'-labels.png')));lab=cv2.remap(L,(U*L.shape[1]-.5).astype('f4'),(V*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);mask=cv2.erode((lab==10).astype('u1'),np.ones((7,7),'u1'))>0;Image.fromarray(mask.astype('u1')*255).save(p/(k+'-sky-762-mask.png'))
 ims=[Image.open(p/f).convert('RGB') for f in [k+'-ref.png','candidate/'+k+'-oidn.png','sky752/'+k+'-oidn.png']];a,b,c=[np.asarray(x,dtype='f4')/255 for x in ims];e0=np.abs(a-b);e1=np.abs(a-c);rows.append({'case':k,'skyPixels':int(mask.sum()),'beforeSkyMAE':float(e0[mask].mean()),'afterSkyMAE':float(e1[mask].mean()),'beforeFullMAE':float(e0.mean()),'afterFullMAE':float(e1.mean()),'beforeNonSkyMAE':float(e0[~mask].mean()),'afterNonSkyMAE':float(e1[~mask].mean())})
 for j,im in enumerate(ims):
  dr.text((j*512+5,i*537+5),['Actual withheld','Existing physical sky','Local actual-source sky'][j],fill='white');out.paste(im,(j*512,i*537+25))
out.thumbnail((1536,1600));out.save(p/'actual-sky752-comparison-private.jpg',quality=94)
r={'actual':True,'pairs':len(rows),'results':rows,'meanSkyReduction':1-np.mean([x['afterSkyMAE'] for x in rows])/np.mean([x['beforeSkyMAE'] for x in rows]),'meanFullReduction':1-np.mean([x['afterFullMAE'] for x in rows])/np.mean([x['beforeFullMAE'] for x in rows]),'limits':'Central dusk only; identical physical geometry/shaders except actual local environment image. Reference-only fixed semantic sky mask. Day/night environments unchanged by mode setup.'};(p/'sky752-evaluation-public.json').write_text(json.dumps(r,indent=2));print(r)

"""Evaluate actual same-camera physical route sky A/B. Reference whole
panoramas are only projected here, never used by renderer or training."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-sky-768-actual');P={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};cases=json.load(open(p/'cases-private.json'));rows=[];ims=[]
for q in cases:
 k=q['key'];a=p/'baseline'/(k+'-oidn.png');b=p/'smooth766'/(k+'-oidn.png')
 if not (a.exists() and b.exists()):continue
 pos=P[q['id']];assert pos['role']=='holdout';R=np.array(q['R']);cam=np.array(pos['rotationCameraToWorld']);f=.5/np.tan(np.deg2rad(q['fov']/2));Y,X=np.mgrid[:512,:512];d=np.stack([(X+.5-256)/512/f,(Y+.5-256)/512/f,np.ones((512,512))],-1);d/=np.linalg.norm(d,axis=-1,keepdims=True);D=d@R@cam;U=np.arctan2(D[...,0],-D[...,2])%(2*np.pi)/(2*np.pi);V=.5-np.arcsin(np.clip(D[...,1],-1,1))/np.pi
 def rem(im,mode):return cv2.remap(im,(U*im.shape[1]-.5).astype('f4'),(V*im.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 I=np.array(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB'));L=np.array(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));ref=rem(I,cv2.INTER_CUBIC);mask=cv2.erode((rem(L,cv2.INTER_NEAREST)==10).astype('u1'),np.ones((7,7),'u1'))>0;Image.fromarray(ref).save(p/(k+'-ref-private.png'));Image.fromarray(mask.astype('u1')*255).save(p/(k+'-sky-mask-private.png'));base=np.array(Image.open(a).convert('RGB'));new=np.array(Image.open(b).convert('RGB'));e0=abs(base.astype('f4')-ref)/255;e1=abs(new.astype('f4')-ref)/255
 rows.append({'case':k,'stationM':q['C'][2],'skyPixels':int(mask.sum()),'baselineSkyMAE':float(e0[mask].mean()),'smoothSkyMAE':float(e1[mask].mean()),'baselineFullMAE':float(e0.mean()),'smoothFullMAE':float(e1.mean()),'baselineNonSkyMAE':float(e0[~mask].mean()),'smoothNonSkyMAE':float(e1[~mask].mean())});ims.append([Image.fromarray(ref),Image.fromarray(base),Image.fromarray(new)])
assert rows
o=Image.new('RGB',(1536,537*len(rows)),(25,25,25));dr=ImageDraw.Draw(o)
for i,im in enumerate(ims):
 for j,a in enumerate(im):dr.text((j*512+5,i*537+5),[rows[i]['case']+' actual withheld','Existing physical sky','Smooth captured dusk'][j],fill='white');o.paste(a,(j*512,i*537+25))
o.thumbnail((1536,1800));o.save(p/'sky768-actual-comparison-private.jpg',quality=92)
r={'actual':True,'pairs':len(rows),'results':rows,'meanSkyReduction':float(1-np.mean([x['smoothSkyMAE'] for x in rows])/np.mean([x['baselineSkyMAE'] for x in rows])),'meanFullReduction':float(1-np.mean([x['smoothFullMAE'] for x in rows])/np.mean([x['baselineFullMAE'] for x in rows])),'limits':'Same geometry/camera, actual physical environment light and sky blend only; sky mask projected from withheld semantic labels. Smooth sky reflects source progression, not exact simultaneous atmosphere.'};(p/'evaluation-768-public.json').write_text(json.dumps(r,indent=2));print(r)

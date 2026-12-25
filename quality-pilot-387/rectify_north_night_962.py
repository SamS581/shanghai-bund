"""Register the actual 2026 CC0 nighttime Bank of China east façade to
the existing source-calibrated daytime *surface atlas* using repeated
architectural aperture marks. This is a plane-wise texture registration,
not a new global camera solution or a measured 3D shape. Hold several
individual marks out from the homography fit."""
from pathlib import Path
import cv2,json,numpy as np
from PIL import Image,ImageDraw
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'night-new-960';base=p/'north-facades-578'
im=Image.open(base/'bank-east-upper-rgba.png').convert('RGBA');day=np.array(im);W,H=im.size
a=np.array(Image.open(d/'dvtor-2026-4.jpg').convert('RGB'));h,w=a.shape[:2];scale=np.array([w/1800,h/1316])
# Repeated patterned vent centers, observed in both actual photographs.
# Atlas coordinates and original resized 1800x1316 photo pixels, grouped by row.
L=[((89,274),(717,395)),((88,404),(717,451)),((88,533),(718,508.5)),((88,663),(718,565.5)),((86,792),(719,622.5)),((84,921),(720,679.5)),((83,1051),(720,736.5))]
R=[((607,267),(891,361)),((607,398),(891,419.5)),((608,527),(892,477.5)),((607,657),(893,537)),((607,786),(894,596.5)),((606,917),(895,656)),((605,1045),(896,715.5))]
tracks=L+R+[((252,215),(768.5,356.5))]
train=[0,1,3,5,6,7,8,10,12,13];reserve=[2,4,9,11,14]
U=np.float32([x[0] for x in tracks]);V=np.float32([x[1] for x in tracks]);M,mask=cv2.findHomography(U[train],V[train],cv2.RANSAC,3.,maxIters=5000,confidence=.995);assert M is not None
pred=cv2.perspectiveTransform(U[None],M)[0];err=np.linalg.norm(pred-V,axis=1)
rep={'homographyAtlasToPhoto1800':M.tolist(),'trainingIndices':train,'trainingInliers':int(mask.sum()),'reservedIndices':reserve,'trainingMedianPx':float(np.median(err[train])),'reservedMedianPx':float(np.median(err[reserve])),'errorsPx':[float(e) for e in err],'limits':'Homography to existing day atlas; source is a new capture of same visible physical façade, not a new global camera or shape. Actual night lighting and window states approximate 2026 observation.'}
rep['accepted']=bool(mask.sum()>=7 and np.median(err[reserve])<5)
print(rep,flush=True)
if rep['accepted']:
 yy,xx=np.mgrid[:H,:W];uv=cv2.perspectiveTransform(np.stack((xx,yy),-1).astype('f4').reshape(1,-1,2),M)[0].reshape(H,W,2)*scale
 color=cv2.remap(a,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 poly=np.array([(690,334),(906,299),(910,913),(905,984),(862,992),(833,978),(817,979),(794,1023),(764,1050),(695,1040),(695,567),(684,545)],float)
 sm=np.zeros((h,w),'u1');cv2.fillPoly(sm,[np.round(poly*scale).astype('i4')],1);sd=cv2.distanceTransform(sm,cv2.DIST_L2,3);alpha=cv2.remap(np.clip(sd/(4*scale.mean()),0,1),uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*day[...,3]/255.
 out=np.dstack([color,np.rint(alpha*255).astype('u1')]);Image.fromarray(out).save(d/'bank-east-night-962-rgba.png')
 rep['supportedResampledTexels']=int((alpha>.05).sum());rep['coverage']=float((alpha>.05).mean())
 src=Image.open(d/'dvtor-2026-4.jpg').resize((1800,1316));dr=ImageDraw.Draw(src)
 for i,(v,q,e) in enumerate(zip(V,pred,err)):
  dr.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='white',width=2);dr.ellipse((q[0]-4,q[1]-4,q[0]+4,q[1]+4),outline='lime' if i in train else 'magenta',width=3);dr.text((q[0]+5,q[1]-9),f'{i}:{e:.1f}',fill='white',stroke_width=1,stroke_fill='black')
 panel=Image.new('RGB',(1248,900),'#111111');crop=src.crop((665,220,935,1050));crop.thumbnail((440,840));panel.paste(crop,(0,24));a0=im.convert('RGB');a0.thumbnail((400,840));panel.paste(a0,(440,24));b=Image.fromarray(out).convert('RGB');b.thumbnail((400,840));panel.paste(b,(840,24));lab=ImageDraw.Draw(panel);lab.text((5,5),'2026 source, green fit / magenta reserve',fill='white');lab.text((445,5),'Existing day atlas',fill='white');lab.text((845,5),'Registered actual night atlas',fill='white');panel.save(d/'bank-east-962-proof-private.jpg',quality=95)
(d/'bank-east-962-public.json').write_text(json.dumps(rep,indent=2))

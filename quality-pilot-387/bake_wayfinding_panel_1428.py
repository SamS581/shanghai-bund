"""Bake actual observed photo appearance for independently qualified
directory 33, with explicit source-view visibility and source-color
consistency. Use training views only for texture. Geometry reserve
source crops test projected gold/paint appearance. Rectification is
not superresolution; readable type is not invented. No scene edit.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/wayfinding-1425');s=p/'planes-1426';o=p/'texture-1428';o.mkdir(exist_ok=True);Q={q['case']:q for q in json.load(open(p/'cases-1425-private.json'))};P=next(q for q in json.load(open(s/'wayfinding-planes-1426-private.json')) if q['candidateAxis']==33);assert P['qualifiedTopPlane'];corners=np.asarray(P['cornersWorldM']);W=144;H=480;cv2.setNumThreads(1)
def src(k):
 q=Q['panel-33-'+k];return cv2.imread(str(p/(q['case']+'-private.jpg')))[...,::-1].copy(),q
def project(q,A):
 v=(A-q['cameraWorldM'])@np.asarray(q['RworldToCamera']).T;return (v[:,:2]/v[:,2:]*q['focalPx']+383.5).astype('f4')
def warp(A,quad,target,wh):
 M=cv2.getPerspectiveTransform(np.asarray(quad,'f4'),np.asarray(target,'f4'));return cv2.warpPerspective(A,M,wh,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT),M
dst=[[0,0],[W-1,0],[W-1,H-1],[0,H-1]]
# v1 exposes the whole sign with no person in front of the face. Edges
# are manually identified on the native source crop, not inferred text.
marks=json.load(open(p/'texture-marks-1428-private.json'));A,q=src('v1');assert q['cameraRole']=='fit';primary,M=warp(A,marks['primaryQuad'],dst,(W,H))
# Actual horizontal separator below the row of directions in v1;
# same physical line in other FIT source photos.
test=cv2.perspectiveTransform(np.array([[marks['separatorSample']]],'f4'),M).ravel();split=int(np.clip(test[1],int(H*.48),int(H*.74)));print('upper height',split,flush=True)
# Only the front upper areas are unoccluded. Source correspondences at
# lower separator row are approximate; reject color-disagreeing samples.
quads=marks['upperQuads']
U=[primary[:split].copy()];V=[np.ones((split,W),bool)]
for k,quad in quads.items():
 a,q=src(k);assert q['cameraRole']=='fit';b,M=warp(a,quad,[[0,0],[W-1,0],[W-1,split-1],[0,split-1]],(W,split));m=np.ones((split,W),bool);m[:5]=False;m[-6:]=False;m[:,:5]=False;m[:,-5:]=False
 # v3 left lower portion is partially occluded (person), predeclared
 # mask; upper supports only in remaining interior.
 if k=='v3':m[int(.88*split):,:int(.48*W)]=False
 if k=='v4':m[int(.9*split):,:int(.16*W)]=False
 # Correct only small cross-view residual translations via actual training
 # image phase correlation; no reserve or generated content used.
 g0=cv2.cvtColor(U[0],cv2.COLOR_RGB2GRAY).astype('f4');g=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY).astype('f4');h=cv2.createHanningWindow((W,split),cv2.CV_32F);shift,response=cv2.phaseCorrelate(g0,g,h);print(k,'align',shift,response,flush=True)
 if np.linalg.norm(shift)<9 and response>.075:
  a0=np.float32([[1,0,-shift[0]],[0,1,-shift[1]]]);b=cv2.warpAffine(b,a0,(W,split),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);m=cv2.warpAffine(m.astype('u1'),a0,(W,split),flags=cv2.INTER_NEAREST)>0
 U.append(b);V.append(m)
U=np.asarray(U);V=np.asarray(V);A=U.astype('f4')/255;Ref=A[1] # closer, more frontal v2
# Where v2 is supported by at least one other camera's comparable actual
# radiance, adopt its clearer source detail. Otherwise retain v1 known
# full face, with explicit unsupported provenance on those texels.
def gold(a):
 r,g,b=np.moveaxis(a,-1,0);return (r>.57)&(g>.49)&(r-b>.095)&(g-b>.085)
golds=gold(A);N=np.zeros((split,W),'i2')
for k in [0,2,3]:
 near=cv2.dilate(golds[k].astype('u1'),np.ones((5,5),'u1'))>0;no=cv2.dilate((~golds[k]).astype('u1'),np.ones((5,5),'u1'))>0
 agree=(golds[1]&near)|(~golds[1]&no);color=np.mean(abs(A[k]-Ref),axis=-1)<.20;N+=V[k]&V[1]&agree&color
supported=(N>=1)&V[1];out=primary.copy();out[:split][supported]=U[1][supported];cor=np.zeros((H,W),'u1');cor[:split][supported]=255;goldOut=gold(out.astype('f4')/255);goldOut[:3]=False;goldOut[-3:]=False;goldOut[:,:3]=False;goldOut[:,-3:]=False
# Physical paint base remains bounded: only actual gold graphics emit,
# dark material receives true physical illumination. Lower motif from
# primary single clear view, explicitly not labeled corroborated.
rgba=np.dstack([out,np.full((H,W),255,'u1')]);Image.fromarray(rgba).save(o/'panel-33-native-display-private.png');Image.fromarray(cor).save(o/'panel-33-corroborated-mask.png');Image.fromarray(goldOut.astype('u1')*255).save(o/'panel-33-gold-emission-mask.png')
# Geometry-reserve appearance test: project actual fixed atlas to
# original calibrated planes; no reserve color fitting or translation.
rows=[];proof=Image.new('RGB',(3*512,2*535),'#222');dr=ImageDraw.Draw(proof)
for i,k in enumerate(['v5','v6']):
 I,q=src(k);assert q['cameraRole']=='geometry-reserve';uv=project(q,corners);target,M=warp(I,uv,dst,(W,H));gt=gold(target.astype('f4')/255);mask=np.zeros((H,W),bool);mask[10:split-10,10:W-10]=True;pred=goldOut&mask;obs=gt&mask
 op=pred.sum();og=obs.sum();a=cv2.dilate(obs.astype('u1'),np.ones((11,11),'u1'))>0;b=cv2.dilate(pred.astype('u1'),np.ones((11,11),'u1'))>0;pr=float((pred&a).sum()/max(1,op));re=float((obs&b).sum()/max(1,og));iou=float((pred&obs).sum()/max(1,(pred|obs).sum()));rows.append({'case':k,'maskedPixels':int(mask.sum()),'actualGoldPixels':int(og),'candidateGoldPixels':int(op),'exactIoU':iou,'tolerance5pxPrecision':pr,'tolerance5pxRecall':re,'qualified':bool(pr>.62 and re>.62 and iou>.19)})
 # projected visual proof: original, geometric plane overlay, rectified
 # atlas and source at the same matched world rectangle.
 im=Image.fromarray(I);im.thumbnail((512,512));proof.paste(im,(0,i*535));overlay=Image.fromarray(I);g=ImageDraw.Draw(overlay);g.line([tuple(x) for x in np.r_[uv,uv[:1]]],fill='#6af1ad',width=3);overlay.thumbnail((512,512));proof.paste(overlay,(512,i*535));a=Image.fromarray(target);b=Image.fromarray(out);a.thumbnail((250,500));b.thumbnail((250,500));proof.paste(a,(1024,i*535));proof.paste(b,(1280,i*535));dr.text((1028,i*535+505),'source rectified | fixed source atlas',fill='white');dr.text((5,i*535+515),f'reserve {k} actual',fill='white');dr.text((517,i*535+515),'measured panel envelope',fill='white')
rep={'candidateAxis':33,'sourceTrainingViews':4,'textureResolution':[W,H],'upperRegionRows':split,'directTrainingTexturePixels':W*H,'corroboratedUpperPixels':int(supported.sum()),'upperCorroboratedFraction':float(supported.mean()),'singleViewLowerRegionPixels':int(W*(H-split)),'nativeGoldGraphicPixels':int(goldOut.sum()),'geometryReserveAppearanceRows':rows,'qualifiedReserveTexture':bool(all(q['qualified'] for q in rows) and supported.mean()>.4),'limits':'Actual direct source panel pixels, manually rectified, upper source agreement and lower single clear source; original low pixel resolution, unreadable text not invented. Geometry reserve source crop is projected using physical plane, no reserve texture fitting. PBR material/scene render still required.'};(o/'texture-1428-public.json').write_text(json.dumps(rep,indent=2));proof.save(o/'texture-reserve-proof-1428-private.jpg',quality=94);print(rep,flush=True)

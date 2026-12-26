"""Panel 03 actual source graphics on qualified 1429 plane. Lower panel
partly human-occluded: preserve only manually visible unoccluded logo
pixels on physical dark backing (no people embedded). Upper graphics
source-color/support qualified across fit cameras. Reserved source crop
tests exact physical projection, no reserve fitting.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/wayfinding-1425');s=p/'planes-1429';o=p/'texture-1430';o.mkdir(exist_ok=True);Q={q['case']:q for q in json.load(open(p/'cases-1425-private.json'))};P=next(q for q in json.load(open(s/'wayfinding-planes-1429-private.json')) if q['candidateAxis']==3);assert P['qualifiedTopPlane'];corners=np.asarray(P['cornersWorldM']);W=144;H=528;cv2.setNumThreads(1)
def src(k):
 q=Q['panel-03-'+k];return cv2.imread(str(p/(q['case']+'-private.jpg')))[...,::-1].copy(),q
def project(q,A):
 v=(A-q['cameraWorldM'])@np.asarray(q['RworldToCamera']).T;return (v[:,:2]/v[:,2:]*q['focalPx']+383.5).astype('f4')
def warp(A,quad,target,wh):
 M=cv2.getPerspectiveTransform(np.asarray(quad,'f4'),np.asarray(target,'f4'));return cv2.warpPerspective(A,M,wh,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT),M
def gold(a):
 r,g,b=np.moveaxis(a,-1,0);return (r>.57)&(g>.49)&(r-b>.095)&(g-b>.085)
dst=[[0,0],[W-1,0],[W-1,H-1],[0,H-1]]
marks=json.load(open(p/'texture-marks-1430-private.json'));a,q=src('v2');assert q['cameraRole']=='fit';uv=project(q,corners);uv[:2]=marks['topCorners'];base,M=warp(a,uv,dst,(W,H));sep=cv2.perspectiveTransform(np.array([[marks['separatorSample']]],'f4'),M).ravel();split=int(np.clip(sep[1],int(H*.48),int(H*.74)));print('split',split,flush=True)
uq=marks['upperQuads'];U=[];V=[]
for k,quad in uq.items():
 I,q=src(k);assert q['cameraRole']=='fit';b,_=warp(I,quad,[[0,0],[W-1,0],[W-1,split-1],[0,split-1]],(W,split));m=np.ones((split,W),bool);m[:5]=False;m[-7:]=False;m[:,:5]=False;m[:,-5:]=False;U.append(b);V.append(m)
A=np.asarray(U,'f4')/255;V=np.asarray(V);ref=A[0];golds=gold(A);N=np.zeros((split,W),'i2')
for k in [1,2]:
 near=cv2.dilate(golds[k].astype('u1'),np.ones((5,5),'u1'))>0;no=cv2.dilate((~golds[k]).astype('u1'),np.ones((5,5),'u1'))>0;N+=V[k]&V[0]&((golds[0]&near)|(~golds[0]&no))&(np.mean(abs(A[k]-ref),axis=-1)<.20)
qual=N>=1;paint=np.median(A[0][~golds[0]&V[0]],axis=0);# actual base paint radiance; physical material separate
out=np.broadcast_to(np.uint8(np.clip(paint*255,0,255)),(H,W,3)).copy();out[:split]=U[0]
# Manually isolate true static graphic on the lower visible sign. Never
# copy surrounding person or hedge; unsupported body stays dark paint.
I,_=src('v2');mask=np.zeros(I.shape[:2],'u1');cv2.fillConvexPoly(mask,np.array(marks['lowerVisibleLogoPolygon'],'i4'),255);m=cv2.warpPerspective(mask,M,(W,H),flags=cv2.INTER_NEAREST)>0;lowgold=gold(base.astype('f4')/255)&m;lowgold[:split]=False;out[lowgold]=base[lowgold];em=gold(out.astype('f4')/255);em[:3]=False;em[-3:]=False;em[:,:3]=False;em[:,-3:]=False;cor=np.zeros((H,W),'u1');cor[:split][qual]=255
Image.fromarray(out).save(o/'panel-03-native-display-private.png');Image.fromarray(em.astype('u1')*255).save(o/'panel-03-gold-emission-mask.png');Image.fromarray(cor).save(o/'panel-03-corroborated-mask.png')
I,q=src('v5');assert q['cameraRole']=='geometry-reserve';uv=project(q,corners);target,_=warp(I,uv,dst,(W,H));mask=np.zeros((H,W),bool);mask[10:split-10,10:W-10]=True;pred=em&mask;obs=gold(target.astype('f4')/255)&mask;v1=cv2.dilate(obs.astype('u1'),np.ones((11,11),'u1'))>0;v2=cv2.dilate(pred.astype('u1'),np.ones((11,11),'u1'))>0;pr=float((pred&v1).sum()/max(1,pred.sum()));re=float((obs&v2).sum()/max(1,obs.sum()));iou=float((pred&obs).sum()/max(1,(pred|obs).sum()))
rep={'candidateAxis':3,'sourceTrainingViews':3,'textureResolution':[W,H],'upperRegionRows':split,'upperCorroboratedPixels':int(qual.sum()),'upperCorroboratedFraction':float(qual.mean()),'lowerDirectLogoPixels':int(lowgold.sum()),'nativeGoldGraphicPixels':int(em.sum()),'geometryReserveAppearanceRows':[{'case':'v5','maskedPixels':int(mask.sum()),'actualGoldPixels':int(obs.sum()),'candidateGoldPixels':int(pred.sum()),'exactIoU':iou,'tolerance5pxPrecision':pr,'tolerance5pxRecall':re}],'qualifiedReserveTexture':bool(pr>.62 and re>.62 and iou>.19 and qual.mean()>.4),'limits':'Actual source graphic, upper multiview agreement, lower actual visible illuminated logo only. Human-occluded lower body is estimated plain dark physical paint. No unreadable characters invented; no actual scene geometry/render yet.'};(o/'texture-1430-public.json').write_text(json.dumps(rep,indent=2));proof=Image.new('RGB',(1536,540),'#222');d=ImageDraw.Draw(proof);im=Image.fromarray(I);im.thumbnail((512,512));proof.paste(im,(0,0));im=Image.fromarray(I);g=ImageDraw.Draw(im);g.line([tuple(x) for x in np.r_[uv,uv[:1]]],fill='#78edb0',width=3);im.thumbnail((512,512));proof.paste(im,(512,0))
for k,B in enumerate([target,out]):
 im=Image.fromarray(B);im.thumbnail((250,500));proof.paste(im,(1024+250*k,0))
d.text((5,516),'actual source geometry reserve',fill='white');d.text((517,516),'measured panel plane',fill='white');d.text((1028,516),'source rectification | fixed atlas',fill='white');proof.save(o/'texture-reserve-proof-1430-private.jpg',quality=94);print(rep,flush=True)

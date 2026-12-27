"""Register licensed historical daylight facade via actual matched windows.
Fit independent plane homographies, never a whole-image sky backdrop.
Source reference is Daniel Case, 2013, CC BY-SA 3.0; current capture is private.
"""
from pathlib import Path
import json,numpy as np,cv2
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
source=cv2.imread(str(R/'hotel-commons-daniel-case-2013-source.jpg'));train=cv2.imread(str(R/'hotel-architecture-training87-private.jpg'))
marks=json.load(open(R/'hotel-2013-day-window-matches-private.json'))
cameras=json.load(open(R/'hotel-architecture-training-cameras-private.json'))
rep={}
for face,d in marks.items():
 if face.endswith('-old87'):continue
 row=str(d.get('trainingRow',87));camera=cameras[row];C=np.array(camera['centerMap']);A=np.array(camera['frame']);K=np.array(camera['K']);train=cv2.imread(str(R/camera['sourceFile']))
 a=np.array(d['dayCropXY'],np.float32)/.3+[400,800]; b=np.array(d['trainingCropXY'],np.float32)+[600,300]; masks=np.array(d['fit'],bool)
 H,ok=cv2.findHomography(a[masks],b[masks],cv2.RANSAC,5.0);assert H is not None
 pred=cv2.perspectiveTransform(a.reshape(-1,1,2).astype(np.float32),H).reshape(-1,2);errs=np.linalg.norm(pred-b,axis=1)
 print(face,'fit',np.round(errs[masks],1),'reserved',np.round(errs[~masks],1))
 # Project model plane directly to calibrated current source and then back
 # into the licensed daylight image. Keep as true 3D world-fixed texture.
 q=np.load(R/f'hotel-corrected-wall-{face}-visibility-private.npz');V=q['vertices'];p=(V-C)@A.T;uv=p[:,:2]/p[:,2,None]*[K[0,0],K[1,1]]+K[:2,2]
 uvday=cv2.perspectiveTransform(uv.reshape(-1,1,2).astype(np.float32),np.linalg.inv(H)).reshape(-1,2)
 W=int(round(np.linalg.norm(V[1]-V[0])*32));Ht=int(round(np.linalg.norm(V[3]-V[0])*32));dst=np.array([[0,Ht-1],[W-1,Ht-1],[W-1,0],[0,0]],np.float32)
 M=cv2.getPerspectiveTransform(uvday.astype(np.float32),dst);atlas=cv2.warpPerspective(source,M,(W,Ht),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 cv2.imwrite(str(R/f'hotel-2013-day-{face}-reference-private.png'),atlas)
 overlay=cv2.warpPerspective(source,H,(train.shape[1],train.shape[0]));poly=np.zeros(train.shape[:2],np.uint8);cv2.fillConvexPoly(poly,uv.astype(np.int32),255);blend=train.copy();blend[poly>0]=cv2.addWeighted(train,.5,overlay,.5,0)[poly>0]
 for i,((x,y),p0) in enumerate(zip(b,pred)):
  cv2.circle(blend,(round(x),round(y)),3,(0,255,0) if masks[i] else (0,255,255),-1);cv2.line(blend,(round(x),round(y)),tuple(p0.astype(int)),(0,0,255),1)
 cv2.imwrite(str(R/f'hotel-2013-day-{face}-alignment-private.png'),blend[300:900,600:1200])
 rep[face]={'trainingMatchCount':int(masks.sum()),'reservedMatchCount':int((~masks).sum()),'medianFitErrorTrainingPx':float(np.median(errs[masks])),'medianReservedErrorTrainingPx':float(np.median(errs[~masks])),'nativeAtlasDimensions':[W,Ht],'sourceQuadInside':bool(np.all(uvday[:,0]>=0)&np.all(uvday[:,0]<source.shape[1])&np.all(uvday[:,1]>=0)&np.all(uvday[:,1]<source.shape[0]))}
 np.savez_compressed(R/f'hotel-2013-day-{face}-registration-private.npz',H=H,sourceQuad=uvday,trainingQuad=uv,atlasTransform=M,errors=errs)
(R/'hotel-2013-day-plane-registration-public.json').write_text(json.dumps({'limits':'One historical 2013 daylight capture, physical windows matched to two current dusk training views; architectural texture only, not current signage/lighting. Whole-photo reserves remain separate. Reserved window marks are validation of mapping, not independent images.','source':'https://commons.wikimedia.org/wiki/File:Hotel_Les_Suites_Orient,_Bund_Shanghai.jpg','author':'Daniel Case','license':'CC BY-SA 3.0','sourceSHA1':'ab10db526a9f2660403cd5cc62c49730a06a7930','faces':rep},indent=2))

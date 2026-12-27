"""Recover supported actual illuminated inset color separately from people
and railing occlusion. Missing cabinet interior remains inferred physical."""
import json,cv2,numpy as np
from pathlib import Path
from scipy.ndimage import distance_transform_edt
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];p=np.array(D['planeOrigin']);U=np.array(D['horizontalAxis']);N=np.array(D['frontNormal']);u0,u1=D['openingLeftU'],D['openingRightU'];y0,y1=D['openingBottomCandidate'],D['openingTop'];W,H=420,520
uu,yy=np.meshgrid(u0+(np.arange(W)+.5)/W*(u1-u0),y1-(np.arange(H)+.5)/H*(y1-y0));P=p+U*uu[...,None]-N*.07;P[...,1]=yy
# Source-specific actual visible upper opening, deliberately reject human
# clothing colors and physical rail partial occlusion. The whole-source
# independent reserve cameras are not used here.
sources=[65,67];poly={65:[[744,743],[831,736],[833,846],[806,837],[784,783],[748,790]],67:[[1067,1019],[1190,983],[1190,1197],[1105,1197],[1080,1140]]}
colors=[];val=[]
for i in sources:
 im=cv2.imread(str(O/f'local-canopy-source{i}-private.jpg'));h,w=im.shape[:2];mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.int32(poly[i])],255);b,g,r=im.astype(np.float32).transpose(2,0,1);mask[~((b>r+20)&(b>g+3)&(g>50))]=0
 co=(P-C[i])@A.T;uv=co[...,:2]/co[...,2,None]*K[0,0]+K[:2,2];x=uv[...,0].astype(np.float32);y=uv[...,1].astype(np.float32);colors.append(cv2.remap(im,x,y,cv2.INTER_LINEAR).astype(float));val.append(cv2.remap(mask,x,y,cv2.INTER_NEAREST)>180)
col=np.stack(colors);V=np.stack(val);delta=np.mean(abs(col[0]-col[1]),axis=2);obs=V.all(0)&(delta<42);col=np.where(obs[...,None],col[1],0);dist,ix=distance_transform_edt(~obs,return_indices=True);fill=dist<7;col[fill&~obs]=col[ix[0][fill&~obs],ix[1][fill&~obs]];alpha=np.uint8(np.clip(1-dist/7,0,1)*255)
cv2.imwrite(str(O/'stairwell-actual-kiosk-inset-native-private.png'),np.dstack([np.uint8(col),alpha]))
(O/'stairwell-actual-kiosk-inset-public.json').write_text(json.dumps({'limits':'Actual blue-lit upper inset colors only from two training photos, consistent pixels; warm/dark person clothing and rail rejected conservatively. No claim full cabinet texture observed, missing region is physical inferred glass.','observedTexels':int(obs.sum()),'size':[W,H],'sources':sources,'boundedFill':int((fill&~obs).sum())},indent=2));print('supported',int(obs.sum()),'of',W*H)

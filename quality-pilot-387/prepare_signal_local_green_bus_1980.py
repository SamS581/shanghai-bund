"""Representative real observed lime-green local city bus. Ground-contact
ray estimates in three separate native training photos; traffic moment may
differ, position is representative only. Actual livery patches private."""
import json,cv2,numpy as np
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=q['C'],q['frame'],q['K'];F=K[0,0]
# Actual rear and front lower body contacts manually read from three native
# source photos. Ground height estimated from mapped local plaza; street bed
# must be independently ray checked before use.
marks={62:[[987,666],[1154,675]],65:[[1016,705],[1252,729]],67:[[1228,788],[1561,839]]}
points=[]
for row,uv in marks.items():
 rays=np.c_[(np.array(uv)-K[:2,2])/F,np.ones(2)]@A;P=C[row]+rays*((-6.4-C[row,1])/rays[:,1])[:,None];points.append(P)
P=np.array(points);rear=np.median(P[:,0],axis=0);front=np.median(P[:,1],axis=0);direction=front-rear;length=float(np.linalg.norm(direction));direction/=length;center=(rear+front)/2
# Actual side paint patch, below black window band and clear of the tree,
# no visitors or surrounding vehicles in polygon.
src=cv2.imread(str(O/'local-canopy-source67-private.jpg'));src2=cv2.imread(str(O/'local-canopy-source65-private.jpg'))
uv=np.float32([[1248,747],[1398,768],[1395,811],[1244,796]]);dst=np.float32([[0,0],[767,0],[767,199],[0,199]]);paint=cv2.warpPerspective(src,cv2.getPerspectiveTransform(uv,dst),(768,200))
# Preserve actual representative color. Mask dark wheel pixels / warm gray
# background; only select vivid green/blue livery.
B,G,R=paint.astype(float).transpose(2,0,1);good=(G>R+8)&(G>B*.86)&(G>65);col=np.median(paint[good],axis=0) if good.any() else [52,164,109]
cv2.imwrite(str(O/'local-green-bus-livery-observed-private.png'),paint)
report={'limits':'Three real training-view ground-contact estimates; candidate length is approx, vehicle may have moved, road height inferred until 3D terrain ray. Actual livery patch from source67 physical side panel, inferred other faces. Separate whole-source reserves excluded.','estimatedLengthM':length,'observedLengthRangeM':np.linalg.norm(P[:,1]-P[:,0],axis=1).tolist(),'medianFrontRearPositionSpreadM':[float(np.median(np.linalg.norm(P[:,0]-rear,axis=1))),float(np.median(np.linalg.norm(P[:,1]-front,axis=1)))],'actualLiveryMedianRGB':col[::-1].tolist(),'sourceRows':list(marks)}
(O/'local-green-bus-preparation-public.json').write_text(json.dumps(report,indent=2));(O/'local-green-bus-preparation-private.json').write_text(json.dumps({'centerMap':center.tolist(),'frontAxisMap':direction.tolist(),'rearMap':rear.tolist(),'frontMap':front.tolist(),'length':length,'width':2.48,'height':3.15,'sourcePoints':{str(i):p.tolist()for i,p in zip(marks,P)}}));print(report)

"""Rectify observed sign plate from three actual source views. Use median
source colors, no generated or inferred/legible wording. Source-derived
pixels and original imagery remain in private authorized workspace."""
import json,cv2,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');m=json.loads((R/'mid-balcony-sign-corner-marks-private.json').read_text())['training'];fit=json.loads((R/'mid-balcony-sign-plane-fit-private.json').read_text())
W,H=96,64;dst=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],np.float32);imgs=[]
for i,quad in m.items():
 im=cv2.imread(str(R/f'mid-balcony-angled-stair-training{i}-private.jpg'));src=(np.asarray(quad,np.float32)*1.5)
 M=cv2.getPerspectiveTransform(src,dst);v=cv2.warpPerspective(im,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);imgs.append(v)
a=np.asarray(imgs,np.float32);median=np.rint(np.median(a,axis=0)).astype(np.uint8);cv2.imwrite(str(R/'mid-balcony-sign-rectified-private.png'),median)
stats={'sourceViews':len(imgs),'resolution':[W,H],'meanInterViewAbsRGBDisagreement':float(np.mean(np.abs(a-median))/255),'limits':'Source observed sign not reconstructed wording. Blur/occlusion and perspective uncertainty limit closeup quality. No external publishing of derivative.'};print(stats);(R/'mid-balcony-sign-texture-public.json').write_text(json.dumps(stats,indent=2))

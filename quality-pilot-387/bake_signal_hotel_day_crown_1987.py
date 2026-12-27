"""Rectify the visibly bounded historical upper crown panels from
Daniel Case 2013 CC BY-SA 3.0; manually marked roof/cornice corners.
These are appearance estimates on the previously reconstructed insets.
"""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
source=cv2.imread(str(R/'hotel-commons-daniel-case-2013-source.jpg'))
quads=[[[110,190],[175,176],[175,119],[111,143]],[[175,176],[242,183],[242,120],[175,119]],[[242,183],[420,225],[420,172],[242,120]]]
out=[]
for k,p in enumerate(quads):
 q=np.load(R/f'hotel-crown-crown-{k}-visibility-private.npz');v=q['vertices'];w=int(np.linalg.norm(v[1]-v[0])*32);h=int(np.linalg.norm(v[3]-v[0])*32);a=np.array(p,np.float32)*5;dst=np.array([[0,h-1],[w-1,h-1],[w-1,0],[0,0]],np.float32);M=cv2.getPerspectiveTransform(a,dst);im=cv2.warpPerspective(source,M,(w,h));cv2.imwrite(str(R/f'hotel-2013-day-crown-{k}-reference-private.png'),im);out.append({'panel':k,'width':w,'height':h,'sourceQuadWithinPhoto':bool(np.all(a>=0)&np.all(a[:,0]<source.shape[1])&np.all(a[:,1]<source.shape[0]))})
(R/'hotel-2013-day-crown-public.json').write_text(json.dumps({'source':'Daniel Case, https://commons.wikimedia.org/wiki/File:Hotel_Les_Suites_Orient,_Bund_Shanghai.jpg','license':'CC BY-SA 3.0 https://creativecommons.org/licenses/by-sa/3.0/','modifications':'Rectified appearance on estimated inset crown planes. Manual corner fit; no independent current daylight image validation.','panels':out},indent=2))

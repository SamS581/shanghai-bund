"""Separate CC BY-SA historical facade rectification from current private
branding image. Clip old photo to building silhouette and keep unsupported
regions transparent. Current sign is a distinct layer, not a relicensed image.
"""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
source=cv2.imread(str(R/'hotel-commons-daniel-case-2013-source.jpg'));mask=np.zeros(source.shape[:2],np.uint8)
poly=np.array([[92,132],[178,104],[244,104],[437,166],[423,174],[429,211],[467,230],[453,239],[478,500],[460,573],[435,620],[100,620],[85,500],[88,222],[76,202],[109,193],[110,146]],np.float32)*5
cv2.fillPoly(mask,[poly.astype(np.int32)],255)
report={}
for face in ('9-10','10-11','11-0'):
 q=np.load(R/f'hotel-2013-day-{face}-registration-private.npz');a=cv2.imread(str(R/f'hotel-2013-day-{face}-reference-private.png'));h,w=a.shape[:2];M=q['atlasTransform'];alpha=cv2.warpPerspective(mask,M,(w,h),flags=cv2.INTER_LINEAR);alpha=cv2.erode(alpha,np.ones((3,3),np.uint8));a=np.dstack([a,alpha]);cv2.imwrite(str(R/f'hotel-2013-day-{face}-clipped-reference-private.png'),a);report[face]={'width':w,'height':h,'validPixels':int((alpha>127).sum()),'alphaCoverage':float((alpha>127).mean())}
 if face=='9-10':
  tr=cv2.imread(str(R/'hotel-architecture-training87-private.jpg'));uv=q['trainingQuad'];M2=cv2.getPerspectiveTransform(uv.astype(np.float32),np.array([[0,h-1],[w-1,h-1],[w-1,0],[0,0]],np.float32));logo=cv2.warpPerspective(tr,M2,(w,h));hsv=cv2.cvtColor(logo,cv2.COLOR_BGR2HSV);bounds=np.zeros((h,w),np.uint8)
  # text is spatially localized; no foliage, sky, or stone outside it
  polygon=np.array([[.15,.16],[.77,.125],[.84,.19],[.82,.25],[.17,.29],[.10,.23]],np.float32)*[w,h];cv2.fillPoly(bounds,[polygon.astype(np.int32)],255)
  value=hsv[:,:,2].astype(float);saturation=hsv[:,:,1].astype(float);alpha=np.clip((value-140)/50,0,1)*np.clip((90-saturation)/50,0,1)*(bounds/255)
  # Restrict to the largest letter-like connected regions; white reflection
  # in nearby windows is not permitted outside the sign's observed boundary.
  labelsN,labels,stats,_=cv2.connectedComponentsWithStats((alpha>.35).astype(np.uint8),8);good=np.zeros((h,w),np.float32)
  for l in range(1,labelsN):
   x,y,ww,hh,area=stats[l]
   if 40<=area<=.08*h*w and hh>=8 and ww>=4:good[labels==l]=1
  good=cv2.dilate(good,np.ones((3,3),np.uint8));alpha=(alpha*good*255).astype(np.uint8);out=np.dstack([logo,alpha]);cv2.imwrite(str(R/'hotel-current-branding-transparent-private.png'),out);report['currentSign']={'visiblePixels':int((alpha>127).sum()),'privateIndependentLayer':True}
(R/'hotel-2013-day-texture-layers-public.json').write_text(json.dumps({'historicalSource':'Daniel Case, Hotel Les Suites Orient, Bund Shanghai, 2013, CC BY-SA 3.0, https://commons.wikimedia.org/wiki/File:Hotel_Les_Suites_Orient,_Bund_Shanghai.jpg','license':'https://creativecommons.org/licenses/by-sa/3.0/','modifications':'Perspective rectification and silhouette alpha clipping; separately stored CC BY-SA 3.0 derivative atlas. Current signage is a different privately provided source layer; not distributed publicly.','limits':'Historic stone/window appearance, not a measurement of present-day glazing or light output. Current sign extracted separately from the observed training source.','textures':report},indent=2))

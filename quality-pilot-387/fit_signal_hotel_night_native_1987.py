"""Register actual 2019 night facade lighting onto the same physical
hotel planes. David Zhang, CC BY-SA 2.0. The panorama is historic,
stitched and tone-mapped; recovered color is appearance, not photometry.
"""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
source=cv2.imread(str(R/'hotel-night-2019-hotel-crop.jpg'));night=json.load(open(R/'hotel-night-2019-window-matches-private.json'));day=json.load(open(R/'hotel-2013-day-window-matches-private.json'));out={}
for face,r in night.items():
 d=day[face];a=np.array(d['dayCropXY'],np.float32)/.3+[400,800];b=np.array(r['nightGridXY'],np.float32)*[source.shape[1]/437,source.shape[0]/620];fit=np.array(r['fit'],bool);assert len(a)==len(b)
 H,ok=cv2.findHomography(a[fit],b[fit],cv2.RANSAC,4.);assert H is not None
 pred=cv2.perspectiveTransform(a.reshape(-1,1,2).astype(np.float32),H).reshape(-1,2);err=np.linalg.norm(pred-b,axis=1);q=np.load(R/f'hotel-2013-day-{face}-registration-private.npz');v=q['sourceQuad'];nightquad=cv2.perspectiveTransform(v.reshape(-1,1,2).astype(np.float32),H).reshape(-1,2);dayatlas=cv2.imread(str(R/f'hotel-2013-day-{face}-reference-private.png'));h,w=dayatlas.shape[:2];dst=np.array([[0,h-1],[w-1,h-1],[w-1,0],[0,0]],np.float32);M=cv2.getPerspectiveTransform(nightquad.astype(np.float32),dst);img=cv2.warpPerspective(source,M,(w,h),flags=cv2.INTER_CUBIC)
 cv2.imwrite(str(R/f'hotel-2019-night-{face}-reference-private.png'),img)
 np.savez_compressed(R/f'hotel-2019-night-{face}-registration-private.npz',H=H,sourceQuad=nightquad,atlasTransform=M,errors=err)
 out[face]={'fitCount':int(fit.sum()),'reserveCount':int((~fit).sum()),'medianFitPxAtCrop':float(np.median(err[fit])),'medianReservedPxAtCrop':float(np.median(err[~fit])),'sourceQuadInside':bool(np.all(nightquad>=0)&np.all(nightquad[:,0]<source.shape[1])&np.all(nightquad[:,1]<source.shape[0])),'atlasDimensions':[w,h]};print(face,out[face],nightquad*np.array([437/source.shape[1],620/source.shape[0]]))
(R/'hotel-2019-night-plane-registration-public.json').write_text(json.dumps({'source':'David Zhang, Bund, Shanghai night panorama, 2019, https://commons.wikimedia.org/wiki/File:Bund,_Shanghai_night_panorama.jpg','license':'CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/','originalSHA1':'e77a1f394d07b647ee1a668d7940991440def249','limits':'A single stitched historical nighttime panorama; held-out window marks are alignment checks, not independent full photographs; actual 2019 lighting colors not current light-state or luminance measurements.','modifications':'Hotel crop, separate perspective-rectified appearance layers.','faces':out},indent=2))

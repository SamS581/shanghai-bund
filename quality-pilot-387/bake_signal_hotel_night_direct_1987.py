"""Direct bounded historical night texture rectification. The initial
unbounded H extrapolates into sky; a landmark-constrained piecewise warp
warped straight window rows. The selected trial uses a single projective
map per physical plane with visually marked true facade boundaries.
"""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
source=cv2.imread(str(R/'hotel-night-2019-hotel-crop-native.png'));scale=np.array([source.shape[1]/437,source.shape[0]/620]);out={}
quad={'9-10':[[69,330],[152,330],[152,125],[68,132]],'10-11':[[152,330],[210,330],[209,125],[152,125]],'11-0':[[210,330],[402,331],[400,134],[209,125]]}
for f,p in quad.items():
 a=cv2.imread(str(R/f'hotel-2013-day-{f}-reference-private.png'));h,w=a.shape[:2];dst=np.array([[0,h-1],[w-1,h-1],[w-1,0],[0,0]],np.float32);q=np.array(p,np.float32)*scale;M=cv2.getPerspectiveTransform(q.astype(np.float32),dst);im=cv2.warpPerspective(source,M,(w,h));cv2.imwrite(str(R/f'hotel-2019-night-{f}-direct-bounded-reference-private.png'),im);out[f]={'size':[w,h],'sourceBounded':bool(np.all(q>=0)&np.all(q[:,0]<source.shape[1])&np.all(q[:,1]<source.shape[0]))}
# Manually bounded photographed upper glass and illuminated roof fascia
# on existing estimated same three fixed crown planes. Preserve physical
# ledges and roof from the prior connected model.
crown=[[[80,122],[151,121],[151,67],[79,73]],[[151,121],[210,122],[210,67],[151,67]],[[210,122],[378,127],[378,74],[210,67]]]
for k,p in enumerate(crown):
 v=np.load(R/f'hotel-crown-crown-{k}-visibility-private.npz')['vertices'];w=int(np.linalg.norm(v[1]-v[0])*32);h=int(np.linalg.norm(v[3]-v[0])*32);dst=np.array([[0,h-1],[w-1,h-1],[w-1,0],[0,0]],np.float32);q=np.array(p,np.float32)*scale;M=cv2.getPerspectiveTransform(q.astype(np.float32),dst);im=cv2.warpPerspective(source,M,(w,h));cv2.imwrite(str(R/f'hotel-2019-night-crown-{k}-direct-reference-private.png'),im);out['crown-'+str(k)]={'size':[w,h],'sourceBounded':bool(np.all(q>=0)&np.all(q[:,0]<source.shape[1])&np.all(q[:,1]<source.shape[0]))}
(R/'hotel-2019-night-direct-bounded-public.json').write_text(json.dumps({'source':'David Zhang, Bund, Shanghai night panorama, 2019, https://commons.wikimedia.org/wiki/File:Bund,_Shanghai_night_panorama.jpg','license':'CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/','sourceOriginalSHA1':'e77a1f394d07b647ee1a668d7940991440def249','modifications':'Hotel crop and manually bounded per-plane projective rectification; historic lighting appearance only. Direct rectification avoids crooked window rows caused by local window-anchor warp but does not have independently validated internal alignment. No present light-state or photometry claimed.','faces':out},indent=2))

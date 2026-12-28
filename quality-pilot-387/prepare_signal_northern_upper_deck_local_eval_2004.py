"""Two additional direct landward panorama views (57/58) NOT used in this
upper-deck fitting. They are local patch evaluation views, not claimed to
be wholly withheld from the entire historic project."""
from pathlib import Path
import numpy as np,cv2,json
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());G=np.load(R/'northern-lawn-landward-calibration-private.npz');A,K=G['A'],G['K'];w,h=1500,1125;u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);d=np.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[0,0],np.ones_like(u)],-1)@A;d/=np.linalg.norm(d,axis=-1,keepdims=True)
for i in (57,):
 loc=d@Q['R'][i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);img=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cv2.imwrite(str(R/f'northern-upper-deck-local-eval{i}-private.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,95])
print('Additional local patch evaluation source view 57 prepared; these were not used in CP998 deck fitting.')

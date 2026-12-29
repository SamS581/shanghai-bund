"""Rectify only observed opaque lower-body paint from training photos.
Window pixels, reflections and possible people are excluded; glazing and
interior are modeled from appearance. Derivatives remain private."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'original-corridor-third-kiosk-fit-private.json'))
def rectify(row,corners,name):
 im=np.asarray(Image.open(R/f'original-corridor-third-west-{row}-train-source-private.jpg').convert('RGB'));W=240;H=324;dest=np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]]);M=cv2.getPerspectiveTransform(np.float32(corners),dest);p=cv2.warpPerspective(im,M,(W,H),flags=cv2.INTER_CUBIC)
 # Under the window: no window or face pixels transferred. White lower opaque panel only.
 p=p[int(.62*H):int(.96*H),int(.04*W):int(.96*W)];Image.fromarray(p).save(R/f'original-corridor-third-kiosk-{name}-opaque-private.jpg',quality=96);return [p.shape[1],p.shape[0]]
M=json.load(open(R/'original-corridor-third-kiosk-marks-private.json'));front=rectify(*M['paint']['front'],'front');side=rectify(*M['paint']['left'],'left');print('rectified opaque panels only',front,side)

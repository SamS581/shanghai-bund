"""Rectify actual rear illuminated menu boards from unobstructed training crops;
no invented lettering or source texture from withheld images."""
from pathlib import Path
import numpy as np,cv2
from PIL import Image
p=Path('quality-pilot-387/vendor-profile-559')
for label,k,pts in [('northern','86.43',[[463,843],[627,838],[629,911],[474,922]]),('southern','-49.73',[[656,706],[753,701],[755,764],[658,769]])]:
 I=np.asarray(Image.open(p/(k+'-train.jpg')).convert('RGB'));uv=np.float32(pts);dst=np.float32([[0,0],[511,0],[511,299],[0,299]]);T=cv2.getPerspectiveTransform(uv,dst);A=cv2.warpPerspective(I,T,(512,300),flags=cv2.INTER_CUBIC);Image.fromarray(A).save(p/(label+'-rear-menu-native.png'))

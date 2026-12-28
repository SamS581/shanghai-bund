"""Matched diagnostic walking crop of existing licensed scan, no source
identity claim. Gradient/detail diagnostics on same actual rendered subject."""
import cv2,numpy as np,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
a=cv2.imread(str(R/'northern-visitor-native-detail-prior-private.png'))[...,::-1].astype(np.float32)/255;b=cv2.imread(str(R/'northern-visitor-native-detail-tiles-private.png'))[...,::-1].astype(np.float32)/255;assert a.shape==b.shape;h,w=a.shape[:2];yy,xx=np.indices((h,w))
# Tight central crop excludes much of background; no auto subject segmentation.
m=(xx>w*.24)&(xx<w*.76)&(yy>h*.10)&(yy<h*.83)
def metrics(im):
 l=im@np.array([.2126,.7152,.0722]);sm=cv2.GaussianBlur(l,(0,0),.65);gx=cv2.Sobel(sm,-1,1,0,ksize=3);gy=cv2.Sobel(sm,-1,0,1,ksize=3);gr=np.sqrt(gx*gx+gy*gy);hp=sm-cv2.GaussianBlur(sm,(0,0),2);return {'meanGradient':float(gr[m].mean()),'highPassMagnitude':float(abs(hp[m]).mean()),'medianLuma':float(np.median(l[m]))}
rep={'limits':'Same camera/light/physical source-licensed anonymous scan. Central region may include background and render noise. Detail metrics not evidence of individual identity, visual review required.','imageDimensions':[w,h],'fixedCentralPixels':int(m.sum()),'prior':metrics(a),'nativeTiles':metrics(b),'centralRGBChange':float(abs(a[m]-b[m]).mean()),'wholeRGBChange':float(abs(a-b).mean())}
print(json.dumps(rep,indent=2));(R/'visitor-native-detail-evaluation-public.json').write_text(json.dumps(rep,indent=2))

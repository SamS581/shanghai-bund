"""Fixed training/reserve water-only polygon metrics at calibrated viewpoints.
Exclude rail, people and moving boats in source; reject comparison if geometry
occludes polygon in render. Match distribution of ripple detail, not exact phase."""
import cv2,numpy as np,json,sys
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
W,H=800,600
# Source-only masks designated before trial, normalized to the source view.
P={
54:[(.18,.435),(.715,.435),(.715,.605),(.52,.64),(.18,.76)],
57:[(.12,.435),(.69,.435),(.69,.595),(.47,.665),(.12,.785)],
60:[(.015,.435),(.55,.435),(.55,.66),(.35,.755),(.015,.83)],
64:[(.015,.455),(.25,.455),(.25,.57),(.015,.57)],
65:[(.015,.46),(.29,.46),(.29,.55),(.015,.55)],
66:[(.03,.45),(.29,.45),(.29,.60),(.06,.61)]}
T={54,60,65}
def read(p):
 im=cv2.imread(str(p));assert im is not None,p
 return cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)[...,::-1]/255.
def stats(im,m):
 g=im@np.array([.2126,.7152,.0722],np.float32)
 lo=cv2.GaussianBlur(g,(0,0),2.5)
 hp=g-lo;gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)/8;gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)/8
 return {'rgbMedian':np.median(im[m],0).tolist(),'rgbMean':im[m].mean(0).tolist(),'lumaQuantiles':np.quantile(g[m],[.10,.5,.9]).tolist(),'highpassRMS':float(np.sqrt(np.mean(hp[m]**2))),'gradXrms':float(np.sqrt(np.mean(gx[m]**2))),'gradYrms':float(np.sqrt(np.mean(gy[m]**2)))}
rows=[]
for i,p in P.items():
 part='training'if i in T else'reserve'
 mask=np.zeros((H,W),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(p)*[W,H]).astype(np.int32)],1)
 # Training 65: exclude the actual source lamp pole (visible in source, absent from old geometry) before comparing ripple appearance.
 if i==65:mask[:,int(.12*W):int(.17*W)]=0
 m=cv2.erode(mask,np.ones((9,9),np.uint8)).astype(bool)
 src=read(R/f'east-water-{part}{i}-private.jpg');a=stats(src,m);r={'row':i,'part':part,'source':a,'pixels':int(m.sum())}
 for tag in sys.argv[1:] or ['prior']:
  f=R/f'east-water-{part}{i}-{tag}-render-private.png'
  if f.exists():
   b=stats(read(f),m)
   r[tag]=b;r[tag+'RGBMedianDifference']=float(np.mean(np.abs(np.array(a['rgbMedian'])-b['rgbMedian'])))
 rows.append(r)
print(json.dumps(rows,indent=2))

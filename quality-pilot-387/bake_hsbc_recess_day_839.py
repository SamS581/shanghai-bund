"""Build three separately rectified, unoccluded photographic bay faces
from a CC0 frontal close photo. Depth and rear-side extent remain inferred;
not a source of new column or window measurements."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates
p=Path('quality-pilot-387');d=p/'hsbc-native-day-838'
src=np.array(Image.open(d/'HSBC Building, Shanghai 20250501-1.jpg').convert('RGB'));scale=src.shape[1]/1500
r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));sp=r['equalColumnSpacingM'];extent=[-10.1,10.1,3.76,18.12];W,H=1212,864
n,y=np.meshgrid(np.linspace(extent[0],extent[1],W),np.linspace(extent[3],extent[2],H));img=np.zeros((H,W,4),np.uint8)
# Four corners of unobstructed masonry between observed column silhouettes.
panels=[[[573,512],[632,512],[617,742],[567,742]],[[690,506],[754,505],[748,742],[687,742]],[[813,503],[884,500],[882,741],[811,741]]]
def homography(a,b):
 rows=[]
 for (x,y),(u,v) in zip(a,b):rows += [[x,y,1,0,0,0,-u*x,-u*y,-u],[0,0,0,x,y,1,-v*x,-v*y,-v]]
 _,_,vh=np.linalg.svd(rows);v=vh[-1].reshape(3,3);return v/v[2,2]
for i,pts in enumerate(panels):
 c=(i-1)*sp;lo=c-2.40;hi=c+2.40;valid=(n>=lo)&(n<=hi)
 X=np.stack([n[valid],y[valid],np.ones(valid.sum())],-1);T=homography([[lo,extent[3]],[hi,extent[3]],[hi,extent[2]],[lo,extent[2]]],pts);uv=X@T.T;uv=uv[:,:2]/uv[:,2:]*scale
 for k in range(3):img[...,k][valid]=np.uint8(map_coordinates(src[...,k],[uv[:,1],uv[:,0]],order=1,mode='nearest'))
 img[...,3][valid]=np.uint8(np.minimum(np.minimum((n[valid]-lo)/.12,(hi-n[valid])/.12),1)*255)
Image.fromarray(img).save(d/'recess-native-day-839-rgba.png')
(d/'recess-839-report.json').write_text(json.dumps({'extentAlongHeightM':extent,'resolution':[W,H],'source':'Suicasmo, HSBC Building, Shanghai 20250501-1.jpg, CC0 1.0','panelsSource1500Px':panels,'coveredTexels':int((img[...,3]>0).sum()),'estimatedRecessDepthM':2.4,'limits':'Three actual visible window-and-masonry bays mapped to estimated plane behind independently measured columns. Mapping and hidden masonry inferred, not a measured new rear depth.'},indent=2))

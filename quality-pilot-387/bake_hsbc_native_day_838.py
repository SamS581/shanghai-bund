"""Native CC0 2025 HSBC facade and independently licensed 2021 frontal
photograph, rectified in measured building coordinates. Separate planes for
facade and recessed bay, reject transient traffic furniture with conservative
source masks. 2025 oblique photograph held out from this bake."""
import numpy as np,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates, binary_erosion, distance_transform_edt
p=Path('quality-pilot-387');d=p/'hsbc-native-day-838'
sources=[
 dict(name='HSBC Building, Shanghai 20250501-1.jpg',credit='Suicasmo',license='CC0 1.0',points=[[448,529],[442,610],[1017,503],[1022,585]],masks=[
  [(275,555),(294,549),(361,613),(377,612),(363,632),(341,626),(323,970),(296,970),(321,591)],
  [(1400,546),(1420,506),(1430,492),(1470,510),(1463,525),(1431,540),(1423,989),(1394,989)],
  [(1370,748),(1440,738),(1455,984),(1375,984)],[(906,910),(982,900),(990,1000),(905,1000)],
  [(0,930),(1500,947),(1500,1000),(0,1000)],
  [(170,759),(195,759),(197,960),(169,960)],[(1202,743),(1253,745),(1253,1000),(1202,1000)]],
  polygon=[(0,395),(541,345),(605,367),(605,410),(915,410),(915,311),(1500,286),(1500,941),(0,921)]),
 dict(name='上海外滩汇丰银行大楼2021.jpg',credit='ScareCriterion12',license='CC BY-SA 4.0',points=[[581,524],[581,574],[917,524],[918,573]],masks=[
  [(526,569),(537,564),(555,587),(557,770),(543,770),(543,585)],
  [(426,644),(456,642),(465,694),(453,769),(433,769)],
  [(1024,637),(1043,637),(1044,775),(1027,775)],[(1208,628),(1231,627),(1233,775),(1214,775)],
  [(307,650),(325,651),(326,774),(307,774)],[(328,724),(342,724),(342,772),(328,772)],
  [(237,750),(1267,753),(1267,790),(237,790)]],
  polygon=[(245,411),(643,411),(643,390),(855,390),(855,411),(1252,411),(1260,480),(1264,766),(231,766),(231,480)])
]
fit=json.load(open(p/'hsbc-front-646/facade-window-fit-655-private.json'))
n0,n1=fit['flankCentersAlongM'];y0=fit['upperWindowCenterY'];y1=fit['middleWindowCenterY']
ground=np.array([[n0,y0],[n0,y1],[n1,y0],[n1,y1]])
def homography(a,b):
 rows=[]
 for (x,y),(u,v) in zip(a,b):
  rows += [[x,y,1,0,0,0,-u*x,-u*y,-u],[0,0,0,x,y,1,-v*x,-v*y,-v]]
 _,_,vh=np.linalg.svd(rows); H=vh[-1].reshape(3,3);return H/H[2,2]
def proj(H,a):
 a=np.asarray(a);q=np.column_stack((a.reshape(-1,2),np.ones(a.size//2)))@H.T;return (q[:,:2]/q[:,2:]).reshape(a.shape)
# Use the measured flank axes for metric scale; outside the four points the
# plane is an explicit extrapolation, not a new geometric measurement.
extent=[-44.,44.,-5.3,26.6]
W,H=3520,1276
n=np.linspace(extent[0],extent[1],W);y=np.linspace(extent[3],extent[2],H);nn,yy=np.meshgrid(n,y);xy=np.stack([nn,yy],-1)
layers=[];meta=[]
for s in sources:
 im=Image.open(d/s['name']).convert('RGB');src=np.asarray(im);scale=im.width/1500
 Hm=homography(ground,np.array(s['points']));uv=proj(Hm,xy)*scale
 mask=Image.new('L',im.size,0);draw=ImageDraw.Draw(mask)
 def poly(v):return [(round(a*scale),round(b*scale)) for a,b in v]
 draw.polygon(poly(s['polygon']),fill=255)
 for m in s['masks']:draw.polygon(poly(m),fill=0)
 valid=(map_coordinates(np.asarray(mask),[uv[...,1],uv[...,0]],order=0,mode='constant',cval=0)>0)
 # Never bake the actual columns into a wall that is behind them.
 valid&=(np.abs(nn)>10.6)|(yy<3.55)|(yy>18.25)
 valid=binary_erosion(valid,iterations=2)
 colors=np.stack([map_coordinates(src[...,k], [uv[...,1],uv[...,0]],order=1,mode='constant',cval=0) for k in range(3)],-1)
 layers.append((colors,valid));meta.append({k:v for k,v in s.items() if k not in ['masks','polygon']}|{'sha256':hashlib.sha256((d/s['name']).read_bytes()).hexdigest(),'nativeDimensions':list(im.size),'homography':Hm.tolist(),'validTexels':int(valid.sum())})
# Use one coherent full-width 2021 plane, 2025 high resolution fills masked regions. Avoid blending misaligned facade detail.
a,va=layers[0];b,vb=layers[1];ov=va&vb
# Normalize only robust overlapping opaque stone and avoid dark window pixels.
stone=ov&(a.min(axis=-1)>90)&(b.min(axis=-1)>90)&(a.max(axis=-1)-a.min(axis=-1)<65)&(b.max(axis=-1)-b.min(axis=-1)<65)
gain=np.clip(np.median(a[stone],axis=0)/np.median(b[stone],axis=0),.8,1.2)
b=np.clip(b*gain,0,255)
alpha=np.minimum(distance_transform_edt(va)/12.,1.)*np.clip(1-distance_transform_edt(vb)/16.,0.,1.)*vb+va*(~vb)
rgb=np.where(va[...,None] & ~vb[...,None],a,np.where(ov[...,None],a*alpha[...,None]+b*(1-alpha[...,None]),b))
valid=va|vb
rgba=np.dstack([np.uint8(np.clip(rgb,0,255)),np.uint8(valid)*255])
Image.fromarray(rgba).save(d/'flank-native-day-838-rgba.png')
rep={'extentAlongHeightM':extent,'resolution':[W,H],'normalOffsetM':fit['normalOffsetM'],'sources':meta,'commonTexels':int(ov.sum()),'opaqueTexels':int(valid.sum()),'source2Gain':gain.tolist(),'limits':'Measured four planar window centers anchor each homography. Exterior plane extrapolation and exposure balance are approximate; center colonnade omitted and independent oblique 2025 photo remains held out. Transient occlusions manually masked, not a true 3D scan. CC BY-SA source derivative remains separately attributed.'}
(d/'atlas-838-report.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

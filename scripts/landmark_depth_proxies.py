"""Geographic tower depth priors from mapped axes, published overall heights
and previously reviewed parametric shapes. Model geometry, not measured scan.
Used only to constrain unstable/inferred photo-depth areas."""
import argparse,json,ctypes
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
def mesh():
 P=[];F=[]
 def loft(x,z,sections,sides=48,triangular=False):
  start=len(P)
  for j,(y,r,theta) in enumerate(sections):
   for i in range(sides):
    a=2*np.pi*i/sides;rr=r*(.85+.15*np.cos(3*a)) if triangular else r;P.append([x+rr*np.cos(a+theta),y,z+rr*np.sin(a+theta)])
   if j:
    b=start+(j-1)*sides;c=start+j*sides
    for i in range(sides):
     k=(i+1)%sides;F.extend([(b+i,b+k,c+i),(b+k,c+k,c+i)])
 def cyl(x,z,y0,y1,r0,r1,sides=24):loft(x,z,[(y0,r0,0),(y1,r1,0)],sides)
 def sphere(x,z,y,r):
  loft(x,z,[(y+r*np.sin(t),max(.05,r*np.cos(t)),0) for t in np.linspace(-np.pi/2,np.pi/2,25)],48)
 def box(x,z,y0,y1,halfwidth,halfdepth,rot=0,shift=0):
  start=len(P);p=np.array([[-halfdepth,-halfwidth],[halfdepth,-halfwidth],[halfdepth,halfwidth],[-halfdepth,halfwidth]])
  p[:,1]+=shift;A=np.array([[np.cos(rot),-np.sin(rot)],[np.sin(rot),np.cos(rot)]]);p=p@A.T+[x,z]
  for y in [y0,y1]:P.extend([[a,y,b] for a,b in p])
  for i in range(4):
   j=(i+1)%4;F.extend([(start+i,start+j,start+i+4),(start+j,start+j+4,start+i+4)])
  F.extend([(start,start+1,start+2),(start,start+2,start+3),(start+4,start+5,start+6),(start+4,start+6,start+7)])
 # Oriental Pearl axis from Wikidata geographic coordinate. Geometry matches
 # the three recognizable spheres, core and antenna.
 x,z=817.2718,-218.8545;cyl(x,z,0,380,9,5)
 for y,r in [(95,25),(263,23),(350,7)]:sphere(x,z,y,r)
 cyl(x,z,380,468,2,.7)
 # Shanghai Tower, continuously twisting rounded triangular profile.
 x,z=1446.49533333,462.26766667;loft(x,z,[(632*t,54*(1-.43*t),t*2.1) for t in np.linspace(0,1,90)],48,True)
 # SWFC: geometrically preserve the aperture; approximate tapered envelope.
 x,z=1607.05285714,347.28857143
 for y0,y1 in zip(np.linspace(0,438,18)[:-1],np.linspace(0,438,18)[1:]):
  half=32-(y0/438)*9;box(x,z,y0,y1,half,22,-.25)
 for sg in [-1,1]:box(x,z,438,480,4,22,-.25,sg*20)
 box(x,z,480,492,21,22,-.25)
 # Jin Mao taper: octagonal stepped silhouette.
 x,z=1453.86185185,271.00222222
 for i in range(12):cyl(x,z,i*29,(i+1)*29,36*(1-i*.057),36*(1-i*.057)*.93,8)
 for i in range(5):cyl(x,z,348+i*11,359+i*11,17-i*2.6,max(.8,15-i*2.6),8)
 cyl(x,z,403,420.5,2,.6,16)
 return np.array(P,np.float32),np.array(F,np.uint32)
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);P,F=mesh();lib=ctypes.CDLL('/tmp/bund-raster-photo-mesh.so');lib.render_depth.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
 views=[v for v in json.load(open(a.dataset/'manifest.json'))['views'] if v['role']=='train'];results=[]
 for i,v in enumerate(views):
  W,H=1100,825;K=np.array(v['K'],np.float32);K[0,:]*=W/v['size'][0];K[1,:]*=H/v['size'][1];K[0,2]+=(W/v['size'][0]-1)*.5;K[1,2]+=(H/v['size'][1]-1)*.5;R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.array(v['cameraWorldM']);pc=(P-C)@R.T;d=pc[:,2];uv=pc[:,:2]/np.maximum(d[:,None],1e-3)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]];proj=np.ascontiguousarray(np.column_stack([uv,d]),np.float32);z=np.full((H,W),np.inf,np.float32);lib.render_depth(proj.ctypes.data,F.ctypes.data,len(F),W,H,z.ctypes.data)
  good=np.isfinite(z);np.savez_compressed(a.out/f'proxy-{i}.npz',depth=np.where(good,z,0),valid=good)
  im=np.array(Image.open(a.dataset/'train/images'/v['name']).convert('RGB').resize((W,H)));contours,_=cv2.findContours(good.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(im,contours,-1,(255,36,36),2);Image.fromarray(im).save(a.out/f'projection-{i}.jpg',quality=92)
  results.append({'sourceOrdinal':i,'projectedProxyPixels':int(good.sum())})
 (a.out/'report.json').write_text(json.dumps({'views':results,'limits':'Four previously mapped landmark parametric shapes, not measured 3D. Red outlines are projected poses; alignment with photo remains approximate.'},indent=2));print(results)
if __name__=='__main__':main()

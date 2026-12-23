"""Rectify two samples of actual 2015 waterfront granite (Soramimi, CC BY-SA 4.0).
Source: https://commons.wikimedia.org/wiki/File:Huangpujiang_River_and_the_Bund_2.jpg
Derived color and normal maps are also CC BY-SA 4.0. Numeric crop coordinates
refer to the contact image of the bottom 42% of the source, scaled to 1600 width.
Color exposure is normalized; material roughness and surface normals are estimates.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np, cv2
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
im=Image.open(a.source).convert('RGB');w,h=im.size;y0=round(h*.58)
im=np.asarray(im)
def patch(q,sz):
    src=np.float32([[x*w/1600,y*w/1600+y0] for x,y in q]);ww,hh=sz
    M=cv2.getPerspectiveTransform(src,np.float32([[0,0],[ww-1,0],[ww-1,hh-1],[0,hh-1]]))
    return cv2.warpPerspective(im,M,sz,flags=cv2.INTER_CUBIC)
def normal(img,seam,sz):
    gray=np.mean(img,axis=-1)/255.
    gray=cv2.GaussianBlur(gray,(3,3),.5)
    # Derive only small-scale bump. Grout seams use a procedural 2-grid rule.
    f=gray-cv2.GaussianBlur(gray,(0,0),6)
    if seam:
        h,w=f.shape
        yy,xx=np.mgrid[:h,:w]
        dx=np.minimum(xx%(w//2),w//2-xx%(w//2))
        dy=np.minimum(yy%(h//2),h//2-yy%(h//2))
        f-=.25*np.exp(-np.minimum(dx,dy)**2/1.8)
    gx=(np.roll(f,-1,1)-np.roll(f,1,1))*.75
    gy=(np.roll(f,-1,0)-np.roll(f,1,0))*.75
    n=np.stack([-gx,gy,np.ones_like(f)],axis=-1);n/=np.linalg.norm(n,axis=-1,keepdims=True)
    return ((n+1)*127.5).astype(np.uint8)
out=[]
for name,q,sz,seam in [
 ('waterfront-granite',[(487,360),(1117,358),(1238,476),(424,479)],(768,384),True),
 ('waterfront-band',[(610,215),(779,214),(785,231),(602,232)],(256,128),False)
]:
    color=patch(q,sz);raw=color.copy()
    # Reduce overcast macro shading. Preserve texture variance and photographed
    # colors, scale average albedo to plausible granite. Not measured reflectance.
    f=color.astype('float32');l=np.mean(f,axis=-1)
    macro=cv2.GaussianBlur(l,(0,0),max(sz)/7)
    f=f/(macro[...,None]+1)*float(np.median(l))
    target=137 if seam else 105; f*=target/np.median(f)
    color=np.clip(f,0,255).astype('uint8')
    if seam:
        # Add fine, repeatable grout at the true tile repeat boundaries.
        yy,xx=np.mgrid[:sz[1],:sz[0]]
        dx=np.minimum(xx%(sz[0]//2),sz[0]//2-xx%(sz[0]//2))
        dy=np.minimum(yy%(sz[1]//2),sz[1]//2-yy%(sz[1]//2))
        alpha=.45*np.exp(-np.minimum(dx,dy)**2/1.7)
        color=(color*(1-alpha[...,None])).astype('uint8')
    for kind,img in [('color',color),('normal',normal(raw,seam,sz))]:
        file=a.output/f'{name}-{kind}.webp';Image.fromarray(img).save(file,quality=90)
        out.append({'file':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
print(json.dumps({'source_sha256':hashlib.sha256(a.source.read_bytes()).hexdigest(),'outputs':out},indent=2))

from pathlib import Path
import json,numpy as np,cv2,xml.etree.ElementTree as ET
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent.parent;O=Path(__file__).resolve().parent
A=np.load(P/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz'); C=A['C'];R=A['R'];cam=json.load(open(P/'west-full-feature-refine-1559/camera-list-1559-private.json'))
files={f.stem:f for fo in [P/'original-panoramas-1497',P/'original-panoramas-1504'] for f in fo.glob('*.jpg')}
root=ET.parse(P/'map/journey-corridor.osm').getroot();o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];ns={n.get('id'):[(float(n.get('lon'))-o['lon'])*o['metersPerDegLon'],(o['lat']-float(n.get('lat')))*o['metersPerDegLat']] for n in root.findall('node')}
poly={q:np.array([ns[n.get('ref')]for n in root.find("way[@id='%s']"%q).findall('nd')])[:-1] for q in ['178410323','178410325']}
W,H,F=1050,650,880
def unit(v):return v/np.linalg.norm(v)
def basis(c):
 f=unit(np.array([40.,12.,425.])-c);rr=unit(np.cross(f,[0,1,0]));u=np.cross(rr,f);return f,rr,u
def project(c,q):
 f,r,u=basis(c);d=q-c;return np.array([F*(d@r)/(d@f)+W/2-.5,H/2-F*(d@u)/(d@f)-.5])
def crop(c,r,i):
 f,rr,u=basis(c); xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5))
 ray=f+xx[:,:,None]/F*rr+yy[:,:,None]/F*u;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);loc=ray@r
 im=cv2.imread(str(files[i]),cv2.IMREAD_REDUCED_COLOR_2);h,w=im.shape[:2];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(loc[...,1]);mx=(th/(2*np.pi)*w-.5).astype('f4');my=((.5-el/np.pi)*h-.5).astype('f4')
 return Image.fromarray(cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1])
def make():
 cv2.setNumThreads(1);ids=[8,12,16,20,26,44,52,60,68];mont=Image.new('RGB',(W*3,H*3))
 for j,i in enumerate(ids):
  im=crop(C[i],R[i],cam[i]['id']);im.save(O/f'club-view-{i:02d}-private.jpg',quality=92);dr=ImageDraw.Draw(im)
  for x in range(0,W,50):dr.line((x,0,x,H-1),fill=(45,75,55));dr.text((x+2,6),str(x),fill='white')
  for y in range(0,H,50):dr.line((0,y,W-1,y),fill=(45,75,55));dr.text((2,y+4),str(y),fill='white')
  for bp, col in zip(poly.values(),['yellow','cyan']):
   for k,(x,z) in enumerate(bp):
    q0=project(C[i],np.array([x,-5.56,z]));q1=project(C[i],np.array([x,27.,z]));dr.line([tuple(q0),tuple(q1)],fill=col,width=2);dr.text(tuple(q1),str(k),fill=col)
   for y in [-5.56,27.]:
    pts=[tuple(project(C[i],np.array([x,y,z]))) for x,z in bp];dr.line(pts+[pts[0]],fill=col,width=2)
  dr.text((W//2,20),f'Capture {i}',fill='white');im.save(O/f'club-overlay-{i:02d}-private.jpg',quality=91);mont.paste(im,((j%3)*W,(j//3)*H))
 mont.resize((2100,1300)).save(O/'club-contact-private.jpg',quality=91)
if __name__=='__main__':make()

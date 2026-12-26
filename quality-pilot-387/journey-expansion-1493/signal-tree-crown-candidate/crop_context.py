from pathlib import Path
import json,numpy as np,cv2,xml.etree.ElementTree as ET,sys
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent.parent;O=Path(__file__).resolve().parent
A=np.load(P/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz'); C=A['C'];R=A['R'];cam=json.load(open(P/'west-full-feature-refine-1559/camera-list-1559-private.json'))
files={f.stem:f for fo in [P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')}
root=ET.parse(P/'map/journey-corridor.osm').getroot();o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];ns={n.get('id'):[(float(n.get('lon'))-o['lon'])*o['metersPerDegLon'],(o['lat']-float(n.get('lat')))*o['metersPerDegLat']]for n in root.findall('node')}
ids0=['178408816','439877626','439877627','446933545','1156865542','1156865543','1156865544','378107164','378107238']
poly={q:np.array([ns[n.get('ref')]for n in root.find("way[@id='%s']"%q).findall('nd')])[:-1]for q in ids0}
targets={'union':([25,20,397],[4,10,18,26,32,40,48,56,64],['178408816'],'yellow'),
'kaishi':([110,18,548],[40,48,52,56,60,64,72,80,88],['439877626','439877627'],'cyan'),
'south':([160,25,620],[60,64,68,72,76,80,82,86,88],['1156865542','1156865543','1156865544','446933545'],'orange'),
'telecom':([10,22,485],[34,38,42,46,50,56,60,64,70],['378107164','378107238'],'lime')}
W,H,F=1080,720,800
def unit(v):return v/np.linalg.norm(v)
def basis(c,target):
 f=unit(np.array(target)-c);rr=unit(np.cross(f,[0,1,0]));u=np.cross(rr,f);return f,rr,u
def project(c,q,target):
 f,r,u=basis(c,target);d=q-c;return np.array([F*(d@r)/(d@f)+W/2-.5,H/2-F*(d@u)/(d@f)-.5])
def crop(c,r,i,target):
 f,rr,u=basis(c,target); xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5))
 ray=f+xx[:,:,None]/F*rr+yy[:,:,None]/F*u;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);loc=ray@r
 im=cv2.imread(str(files[i]),cv2.IMREAD_REDUCED_COLOR_2);h,w=im.shape[:2];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(loc[...,1]);mx=(th/(2*np.pi)*w-.5).astype('f4');my=((.5-el/np.pi)*h-.5).astype('f4')
 return Image.fromarray(cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1])
def make(kind):
 cv2.setNumThreads(1);target,ids,which,col=targets[kind];mont=Image.new('RGB',(W*3,H*3));ys={'178408816':24.,'439877626':25.,'439877627':16.,'446933545':70.,'1156865542':18.,'1156865543':38.,'1156865544':32.,'378107164':28.,'378107238':50.}
 for j,i in enumerate(ids):
  im=crop(C[i],R[i],cam[i]['id'],target);im.save(O/f'{kind}-view-{i:02d}-private.jpg',quality=92);dr=ImageDraw.Draw(im)
  for x in range(0,W,50):dr.line((x,0,x,H-1),fill=(45,75,55));dr.text((x+2,6),str(x),fill='white')
  for y in range(0,H,50):dr.line((0,y,W-1,y),fill=(45,75,55));dr.text((2,y+4),str(y),fill='white')
  for jj,way in enumerate(which):
   bp=poly[way];clr=['yellow','cyan','orange','pink'][jj];Y=ys[way]
   for k,(x,z) in enumerate(bp):
    q0=project(C[i],np.array([x,-5.56,z]),target);q1=project(C[i],np.array([x,Y,z]),target)
    if np.linalg.norm(q0)>1e5 or np.linalg.norm(q1)>1e5:continue
    dr.line([tuple(q0),tuple(q1)],fill=clr,width=2);dr.text(tuple(q1),f'{way[-3:]}:{k}',fill=clr)
   for y in [-5.56,Y]:
    pts=[tuple(project(C[i],np.array([x,y,z]),target)) for x,z in bp];dr.line(pts+[pts[0]],fill=clr,width=2)
  dr.text((W//2,20),f'Capture {i}',fill='white');im.save(O/f'{kind}-overlay-{i:02d}-private.jpg',quality=91);mont.paste(im,((j%3)*W,(j//3)*H))
 mont.resize((2160,1440)).save(O/f'{kind}-contact-private.jpg',quality=90)
if __name__=='__main__':
 for kind in sys.argv[1:] or targets:make(kind)

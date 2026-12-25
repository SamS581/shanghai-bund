"""Rectify actual static historic tower photographs into fixed physical
rectangular wall coordinates. Geometry from joint multicamera fits 611/612.
Source chosen by visible angle and projected texel density; use a small
robust 2D correction from measured training-landmark residual, no holdout
photo and no per-view billboard. Source masks avoid sampling other planes.
Night/day separate mode trials, no geometry accuracy claim for obscured sides."""
import cv2,numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'customs-tower-native-614';out.mkdir(exist_ok=True);N=p/'customs-north-clock-598';S=p/'customs-south-clock-592'
coreAll=json.load(open(S/'tower-shell-fit-611-private.json'));core=coreAll['fit'];lower=json.load(open(S/'lower-shaft-fit-612-private.json'))
sources=[]
for sd,path in [('n',N),('s',S)]:
 for q in json.load(open(path/'manifest.json'))['sources']:
  q['side']=sd;q['dir']=path;q['z']=int(q['key'].replace('view-',''));sources.append(q)
def geom(f):
 ang=np.deg2rad(f['orientationEastDeg']);E=np.array([np.cos(ang),0,np.sin(ang)]);N=np.array([np.sin(ang),0,-np.cos(ang)]);C=np.array([f['centerXZ'][0],0,f['centerXZ'][1]]);he,hn=f['halfWidthsM'];return C,E,N,he,hn
def world(f,face,u,v):
 C,E,N,he,hn=geom(f)
 # U increases left-to-right in the face's outside view; V bottom to top.
 n,t,hwidth={'east':(E,-N,hn),'north':(N,E,he),'south':(-N,-E,he),'west':(-E,N,hn)}[face];depth=he if face in ('east','west') else hn
 return C+n*depth+t*((np.asarray(u)-.5)*2*hwidth)[...,None]+np.array([0,1,0])*(f['bottomHeightM']+(f['topHeightM']-f['bottomHeightM'])*np.asarray(v))[...,None],n
def px(X,q):
 X=np.asarray(X);r=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];return r[...,:2]/r[...,2,None]*[W*fx,H*fy]+[W*cx,H*cy]
def corr(f,face,q,kind):
 # 2D observed corner offsets; use only matching visible-face corner tracks.
 v=[]
 if kind=='clock':
  kaxes={'east':('NE','SE'),'north':('NE','NW'),'south':('SE','SW')}
  for key,t in coreAll['tracks'].items():
   if not key.startswith(kaxes[face]) or q['side']!=t['viewSide']:continue
   point=t['observations'].get(str(q['z']))
   if point is None:continue
   X=np.array(core['cornerXYZ'][key]);v.append(np.array(point)-px(X,q))
 else:
  kaxes={'east':('NE','SE'),'north':('NE','NW'),'south':('SE','SW')}
  for key,(side,tracks) in lower['tracks'].items():
   if not key.startswith(kaxes[face]) or side!=q['side']:continue
   point=tracks.get(str(q['z']))
   if point is None:continue
   X=np.array(lower['cornerXYZ'][key]);v.append(np.array(point)-px(X,q))
 if not v:return np.zeros(2),0
 return np.clip(np.median(v,axis=0),-4,4),len(v)
def bake(kind,f,face):
 P,n=world(f,face,.5,.5);candidates=[]
 for q in sources:
  cam=np.array(q['cameraWorldM']);d=cam-P;angle=float(n@d/np.linalg.norm(d))
  if angle<.27:continue
  co,_=world(f,face,np.array([0,1,1,0]),np.array([0,0,1,1]));uv=px(co,q);area=abs(cv2.contourArea(uv.astype('f4')));delta,m=corr(f,face,q,kind)
  # Prefer frontal and sharp; prioritize local corner support.
  score=area*angle**.8*(1.0+.10*min(m,3))
  candidates.append((score,q,delta,m,angle,area))
 candidates.sort(key=lambda x:x[0],reverse=True)
 score,q,delta,m,angle,area=candidates[0];W,H=360,384;y,x=np.mgrid[:H,:W];u=(x+.5)/W;v=1-(y+.5)/H;V,n=world(f,face,u,v);xy=px(V,q)+delta
 A=np.asarray(Image.open(q['dir']/(q['key']+'.jpg')).convert('RGB'));rgb=cv2.remap(A,xy[...,0].astype('f4'),xy[...,1].astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
 # Keep border actual color for seam but make outer 2% fade to masonry
 # fallback, mitigating actual corner uncertainty. Do not mix other face.
 alpha=np.clip(np.minimum.reduce([u,1-u,v,1-v])/.025,0,1)
 # Dusk observed photo has lit clock. For physically shaded day/night stone
 # albedo remove dial by mask, leave separate explicit measured dial mesh.
 if kind=='clock':
  # Fit source bright disk in rectified face. Circle mask around actual
  # clock disk helps align the separate disk in world coordinates.
  R=rgb.astype('f4')/255.;hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
  yellow=((R[:,:,0]>.55)&(R[:,:,1]>.48)&(R[:,:,2]<.85)&(R[:,:,0]>R[:,:,2]*1.10)&(u>.08)&(u<.92)&(v>.12)&(v<.88)).astype('u1')
  contours,_=cv2.findContours(yellow,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  cc=max(contours,key=cv2.contourArea);(cx,cy),(aa,bb),am=cv2.fitEllipse(cc) if len(cc)>5 else ((W/2,H/2),(W*.65,H*.65),0)
  dxy=np.sqrt(((x-cx)/(max(aa,bb)*.62))**2+((y-cy)/(max(aa,bb)*.62))**2);diskMask=np.clip((dxy-.90)/.12,0,1);alpha*=diskMask
  dial={'uv':[float(cx/W),float(1-cy/H)],'ellipsePx':[float(aa),float(bb)],'sourceDiskAreaPx':float(cv2.contourArea(cc))}
 else:dial=None
 rgba=np.dstack([rgb,np.uint8(alpha*255)]);name=f'{kind}-{face}.png';Image.fromarray(rgba).save(out/name)
 return {'texture':name,'source':str(q['dir'].name)+'/'+q['key'],'photoAngleCos':angle,'photoProjectedAreaPx':area,'sourceLandmarkCorrectionPx':delta.tolist(),'sourceUsedCornerObservations':m,'dialDetection':dial,'limits':'Actual perspective crop sampled by measured rectilinear wall. Approx source corner correction and edge fade; unobserved back face omitted.'}
rep={'dusk':{}}
for kind,f in [('clock',core),('shaft',lower)]:
 for face in ['east','north','south']:rep['dusk'][kind+'-'+face]=bake(kind,f,face)
rep['geometryLimits']='Fixed physical walls; photometric appearance from single real training view per face. Day/night texture transfer separate, no independent holdout used.'
(out/'bake-report-private.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
o=Image.new('RGB',(900,630),(28,28,28));d=ImageDraw.Draw(o)
for i,(key,q) in enumerate(rep['dusk'].items()):
 im=Image.open(out/q['texture']).convert('RGBA');im.thumbnail((300,288));x=i%3*300;y=i//3*315;o.paste(im,(x,y+18),im);d.text((x+5,y+3),key+' '+q['source'].split('/')[-1],fill='white')
o.save(out/'dusk-atlas-preview-private.jpg',quality=94)

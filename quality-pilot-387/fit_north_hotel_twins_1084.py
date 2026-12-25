"""Explicit Hyatt on the Bund twin tower roofs and wall envelopes. Twin
building parts are mapped separately from the four-level podium; prior
scene incorrectly extruded the entire wrapper to 118.4m. Fit the individual
parts to TRAIN silhouette edges and retain a low podium as a hypothesis.
No global segmentation-score optimization, no held-out fit."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'hotel-twins-1084';d.mkdir(exist_ok=True);G=json.load(open(p/'actual-north-context-1029-private.json'));V={q['name']:q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='train'}
# Each entry is approximate visible roof left/right silhouette coordinates.
marks={98:{'train--189':[[289,177],[378,170]],'train--142':[[284,187],[374,179]],'train--91':[[285,196],[367,189]],'train--21':[[279,215],[351,208]],'train-59':[[287,225],[351,219]],'train-150':[[301,236],[359,232]],'train-250':[[303,241],[357,237]]},99:{'train--189':[[403,198],[509,200]],'train--142':[[398,208],[490,209]],'train--91':[[392,216],[484,217]],'train--21':[[376,232],[463,232]],'train-59':[[382,240],[459,239]],'train-150':[[390,247],[458,249]],'train-250':[[388,250],[455,251]]}}
def project(X,q):
 r=(np.asarray(X)-q['C'])@np.asarray(q['R']).T;return r[...,:2]/r[...,2,None]*q['F']+[q['shape'][1]/2,q['shape'][0]/2]
def fitRing(id):
 old=np.asarray(G[id]['V']);P=old[old[:,1]>90][:,[0,2]];P=np.unique(np.round(P,6),axis=0);center=P.mean(0)
 def apply(x):
  dx,dz,sx,sz,h,gx,gz=x;Y=center+(P-center)*[sx,sz]+[dx,dz];Z=h+((Y-center-[dx,dz])*[gx,gz]).sum(1);return np.column_stack([Y[:,0],Z,Y[:,1]])
 def err(x):
  ring=apply(x);R=[]
  for name,m in marks[id].items():
   uv=project(ring,V[name]);left=uv[np.argmin(uv[:,0])];right=uv[np.argmax(uv[:,0])];R.extend((left-np.array(m[0]))/3.5);R.extend((right-np.array(m[1]))/3.5)
  R.extend([x[0]/8,x[1]/8,(x[2]-1)/.17,(x[3]-1)/.17,(x[4]-130)/15,x[5]/.12,x[6]/.12]);return np.array(R)
 best=least_squares(err,[0.,0.,1.,1.,129.,0.,0.],bounds=([-14,-14,.7,.7,110,-.25,-.25],[14,14,1.3,1.3,146,.25,.25]),loss='soft_l1',f_scale=1.5,diff_step=.001,max_nfev=500)
 dx,dz,sx,sz,h,gx,gz=best.x;new=old.copy();new[:,[0,2]]=center+(old[:,[0,2]]-center)*[sx,sz]+[dx,dz];high=old[:,1]>90;new[high,1]=h+((new[high][:,[0,2]]-center-[dx,dz])*[gx,gz]).sum(1)
 rows=[]
 for k,m in marks[id].items():
  uv=project(apply(best.x),V[k]);a=uv[np.argmin(uv[:,0])];b=uv[np.argmax(uv[:,0])];rows.append({'case':k,'leftErrorPx':float(np.linalg.norm(a-m[0])),'rightErrorPx':float(np.linalg.norm(b-m[1]))})
 return {'id':id,'object':G[id]['object'],'vertices':new.tolist(),'faces':G[id]['F'],'roofRing':apply(best.x).tolist(),'fit':dict(zip(['deltaX','deltaZ','scaleX','scaleZ','roofHeightM','roofSlopeX','roofSlopeZ'],map(float,best.x))),'rows':rows,'medianEdgeErrorPx':float(np.median([q[k] for q in rows for k in ['leftErrorPx','rightErrorPx']]))}
R=[fitRing(i) for i in [98,99]];# Four-level source OSM wrapper, estimate roof 17.5m; do not use 118m shell.
w=np.asarray(G[80]['V']);w[w[:,1]>30,1]=17.5
record={'towers':R,'podium':{'id':80,'object':G[80]['object'],'vertices':w.tolist(),'faces':G[80]['F'],'topM':17.5},'sources':['OSM 189037696 building:levels=4; 446937834 / 446937836 building:part=tower, levels=32 (ODbL 1.0)','https://www.hyatt.com/grand-hyatt/en-US/shang-hyatt-on-the-bund-shanghai/rooms','https://www.hkexnews.hk/listedco/listconews/sehk/2011/0406/ltn201104061012.pdf'],'limits':'Individual roof silhouette fit is approximate: envelope and roof not detailed glass/actual structure. Map podium level count supports reducing erroneous 118.4m wrapper; 17.5m actual podium height is estimated, not measured. Other foreground objects may falsely occlude the twins.'};(d/'geometry-1084-private.json').write_text(json.dumps(record,indent=2));(d/'marks-1084-private.json').write_text(json.dumps(marks,indent=2));report={'towers':[{k:r[k] for k in ['object','fit','medianEdgeErrorPx','rows']} for r in R],'podiumMappedLevels':4,'priorPodiumHeightM':118.4,'candidatePodiumHeightM':17.5,'limits':record['limits']};(d/'report-1084-public.json').write_text(json.dumps(report,indent=2));font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16);proof=Image.new('RGB',(3*500,3*350),'#222');D=ImageDraw.Draw(proof)
for j,(k,q) in enumerate(V.items()):
 im=Image.open(p/(k+'-private.png')).convert('RGB');dr=ImageDraw.Draw(im)
 for r in R:
  uv=project(np.array(r['vertices']),q);roof=project(np.asarray(r['roofRing']),q);h=cv2.convexHull(roof.astype('f4')).reshape(-1,2);dr.line([tuple(x) for x in h]+[tuple(h[0])],fill='#55ffad',width=2)
  for f in r['faces']:
   if len(f)==4:dr.line([tuple(uv[x]) for x in f]+[tuple(uv[f[0]])],fill='#55ffad',width=1)
  for a in marks[r['id']][k]:dr.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),fill='#ffcc4d')
 im=im.crop((230,120,555,430));im.thumbnail((490,320));proof.paste(im,(500*(j%3),350*(j//3)));D.text((500*(j%3)+3,350*(j//3)+323),k+' | green fitted tower, yellow measured edge',font=font,fill='white')
proof.save(d/'training-proof-1084-private.jpg',quality=93);print(report,flush=True)

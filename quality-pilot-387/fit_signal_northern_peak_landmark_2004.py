"""Detect the distinctive unmodeled northern peaked roof in multi-view source
images. Robust skyline-edge landmarks only, no candidate building identity
or exact surveyed elevation until map association and independent render."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()}
marks={};sheet=Image.new('RGB',(800,len(cs)*90),'#222');draw=ImageDraw.Draw(sheet)
for j,(i,q) in enumerate(cs.items()):
 if i not in corr:continue
 im=Image.open(R/f'{q["prefix"]}-{q["part"]}{i}-private.jpg').convert('RGB');a=np.asarray(im).astype(np.float32)/255;sky=np.median(a[100:120,850:960],axis=(0,1));d=sky[0]-a[:,:,0];S=[]
 for x in range(830,980):
  y=np.flatnonzero(d[130:255,x]>.13);S.append((130+y[0] if len(y) else 255,x))
 S=np.array(S);y=S[:,0].min();near=S[S[:,0]<=y+1];x=float(np.median(near[:,1]));marks[i]=[x,float(y)];crop=im.crop((830,150,980,240)).resize((150,90));sheet.paste(crop,(0,j*90));draw.ellipse((x-830-3,j*90+y-150-3,x-830+3,j*90+y-150+3),outline='yellow',width=2);draw.text((160,j*90+8),f'{i} {q["part"]}: peak detection',fill='white')
sheet.save(R/'northern-peaked-roof-source-marks-private.jpg',quality=92)
tr=[i for i in marks if cs[i]['part']=='training'];rv=[i for i in marks if cs[i]['part']=='reserve']
def project(i,p,variant):
 q=cs[i];v=(p-C[i])@np.array(q['cameraFrame']).T;uv=np.array(q['principal'])+q['focalPx']*v[:2]/v[2]
 if variant!='raw':uv+=off[i]
 if variant=='dual':
  d=corr[i];w=(d['xMagnolia']-uv[0])/(d['xMagnolia']-d['xClock']);uv+=w*np.array([d['relativeDx'],d['relativeDy']])
 return uv
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  q=meta[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0)
results=[]
for variant in ('raw','anchor','dual'):
 def err(p,rows):return np.array([project(i,p,variant)-marks[i]for i in rows])
 # Bounding depth broad enough to allow unknown scenery beyond river bend.
 x=least_squares(lambda p:err(p,tr).ravel(),[250,120,-1000],bounds=([-1000,20,-4200],[2000,450,-300]),loss='soft_l1',f_scale=2.).x
 e=abs(err(x,tr));v=abs(err(x,rv));geo=(np.array([x[0],-x[2]])+O)/scale+center
 o=dict(variant=variant,point=x.tolist(),geographic=geo.tolist(),trainingCount=len(tr),reserveCount=len(rv),trainingMedian=float(np.median(e)),reserveMedian=float(np.median(v)),reserveWorst=float(v.max()),reserveResiduals={str(i):q.tolist()for i,q in zip(rv,err(x,rv))});results.append(o);print({k:v for k,v in o.items()if k!='reserveResiduals'},flush=True)
(R/'northern-peaked-roof-pointfit-private.json').write_text(json.dumps(dict(results=results,marks=marks),indent=2))

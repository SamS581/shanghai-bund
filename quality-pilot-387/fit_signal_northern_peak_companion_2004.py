"""Fit an adjacent northern tower using the mapped footprint and source roof
span. No building identity claim, reserved photos not used in shape fitting.
Public map © OSM contributors ODbL 1.0; scene depth approximate."""
import numpy as np,json,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()};S=json.load(open(R/'northern-peaked-roof-mapshape-private.json'));marks={};sheet=Image.new('RGB',(800,len(S['marks'])*94),'#222');draw=ImageDraw.Draw(sheet)
for j,(k,v) in enumerate(S['marks'].items()):
 i=int(k);q=cs[i];px,py,*_=v;im=Image.open(R/f'{q["prefix"]}-{q["part"]}{i}-private.jpg').convert('RGB');a=np.asarray(im).astype(float)/255;sky=np.median(a[100:120,850:960],axis=(0,1));d=sky[0]-a[:,:,0];x0=int(px+23);x1=int(px+70);ys=[]
 for x in range(x0,x1):
  yy=np.flatnonzero(d[int(py+8):int(py+50),x]>.13);ys.append(int(py+8)+(yy[0]if len(yy)else 42))
 ys=median_filter(ys,size=5);h=np.min(ys);valid=np.flatnonzero(ys<=min(py+33,h+9));
 if len(valid)<6:continue
 l=x0+valid.min();rr=x0+valid.max();marks[i]=[float(l),float(rr),float(np.median(np.sort(ys)[:max(5,len(valid)//3)]))];crop=im.crop((int(px-30),int(py-12),int(px+82),int(py+58))).resize((168,94));sheet.paste(crop,(0,j*94));draw.rectangle(((l-int(px-30))*1.5,j*94+(marks[i][2]-int(py-12))*94/70,(rr-int(px-30))*1.5,j*94+(marks[i][2]-int(py-12))*94/70+2),outline='yellow');draw.text((180,j*94+8),f'{i} {q["part"]}',fill='white')
sheet.save(R/'northern-peak-companion-marks-private.jpg',quality=93)
tr=[i for i in marks if cs[i]['part']=='training'];rv=[i for i in marks if cs[i]['part']=='reserve']
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  q=meta[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0);root=ET.parse(R/'public-local-bund-map-recovered.xml').getroot();nd={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')}
def project(i,W):
 q=cs[i];v=(W[..., [0,2,1]]*[1,1,-1]-C[i])@np.array(q['cameraFrame']).T;uv=np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]+off[i];d=corr[i];w=(d['xMagnolia']-uv[...,0])/(d['xMagnolia']-d['xClock']);return uv+w[...,None]*np.array([d['relativeDx'],d['relativeDy']])
results=[]
for id in ('446933497','446933531','446937834'):
 w=next(w for w in root.findall('way')if w.get('id')==id);P=(np.array([nd[o.get('ref')]for o in w.findall('nd')])-center)*scale-O;P=P[:-1]if np.linalg.norm(P[0]-P[-1])<.01 else P;cent=P.mean(0)
 def mesh(p):
  dx,dy,h,k=p;B=cent+(P-cent)*k+[dx,dy];return np.c_[B,np.full(len(B),h)]
 def err(p,rows):
  W=mesh(p);return np.array([np.array([a[:,0].min(),a[:,0].max(),a[:,1].min()])-marks[i]for i in rows for a in [project(i,W)]])
 def cost(p):return np.r_[err(p,tr).ravel(),p[:2]/3,(p[3]-1)/.2]
 v=least_squares(cost,[0,0,105,1],bounds=([-10,-10,50,.65],[10,10,160,1.15]),loss='soft_l1',f_scale=1.5).x;T=err(v,tr);V=err(v,rv);o=dict(osmWay=id,params=v.tolist(),footprint=mesh(v)[:,:2].tolist(),height=float(v[2]),trainingMedianPx=float(np.median(abs(T))),reserveMedianPx=float(np.median(abs(V))),reserveWorstPx=float(abs(V).max()),trainingCount=len(tr),reserveCount=len(rv));results.append(o);print({k:v for k,v in o.items()if k!='footprint'},flush=True)
(R/'northern-peak-companion-fit-private.json').write_text(json.dumps(dict(results=results,marks=marks),indent=2))

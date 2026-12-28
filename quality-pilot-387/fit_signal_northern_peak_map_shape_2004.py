"""Fit observed peak and paired shoulder roof silhouettes inside nearby mapped
building candidates; no name assertion. Public OSM map ODbL 1.0. Training-only
physical shape estimation, independent reserved roof measurements."""
import numpy as np,json,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()};S=json.load(open(R/'northern-peaked-roof-pointfit-private.json'));peaks={int(i):v for i,v in S['marks'].items()};tr=[i for i in peaks if cs[i]['part']=='training'];rv=[i for i in peaks if cs[i]['part']=='reserve'];seed=np.array(next(q['point']for q in S['results']if q['variant']=='dual'))
# Crown 12 pixels below peak: trace contiguous non-sky width, rather than a
# subjective choice of shoulders hidden by the adjoining block.
marks={}
for i in peaks:
 q=cs[i];im=Image.open(R/f'{q["prefix"]}-{q["part"]}{i}-private.jpg').convert('RGB');a=np.asarray(im).astype(float)/255;sky=np.median(a[100:120,850:960],axis=(0,1));x,y=peaks[i];k=int(y+12);v=(sky[0]-a[k,:,0])>.13;c=int(x);l=c;r=c
 while l>c-50 and v[l-1]:l-=1
 while r<c+50 and v[r+1]:r+=1
 if r-l>6:marks[i]=[x,y,float(l),float(r),float(k)]
tr=[i for i in tr if i in marks];rv=[i for i in rv if i in marks]
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  q=meta[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0);root=ET.parse(R/'public-local-bund-map-recovered.xml').getroot();nd={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')}

def project(i,W):
 q=cs[i];v=(W[..., [0,2,1]]*[1,1,-1]-C[i])@np.array(q['cameraFrame']).T;uv=np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]+off[i];d=corr[i];w=(d['xMagnolia']-uv[...,0])/(d['xMagnolia']-d['xClock']);return uv+w[...,None]*np.array([d['relativeDx'],d['relativeDy']])

def signed_dist(pts,P):
 pts=np.atleast_2d(pts);A=P;B=np.roll(P,-1,axis=0);v=B-A;den=np.maximum(np.sum(v*v,-1),1.e-8);p=pts[:,None,:];t=np.clip(np.sum((p-A)*v,-1)/den,0,1);closest=A+t[...,None]*v;d=np.linalg.norm(closest-p,axis=-1).min(-1);y=pts[:,1,None];x=pts[:,0,None];mask=(A[:,1]>y)!=(B[:,1]>y);den0=B[:,1]-A[:,1];den0=np.where(abs(den0)<1.e-12,1.e-12,den0);cross=x<(B[:,0]-A[:,0])*(y-A[:,1])/den0+A[:,0];inside=(np.count_nonzero(mask&cross,axis=-1)%2)==1;return np.where(inside,d,-d)
# Rounded, asymmetric crown expands downwards from peak. Use a horizontal ring
# at the measured lower pixel scanline: projected surface intersection is
# solved over a sequence of nested rings, not treated as a screen billboard.
ang=np.linspace(0,2*np.pi,64,endpoint=False)

def crown(p):
 x,y,h,cap,wx,wy,rot=p;xx=np.cos(ang)*wx/2;yy=np.sin(ang)*wy/2;ca,sa=np.cos(rot),np.sin(rot);B=np.c_[ca*xx-sa*yy,sa*xx+ca*yy];u=np.linspace(0,1,25);r=np.sin(np.pi/2*(1-u))**.66;return np.stack([np.c_[np.array([x,y])+v*B,np.full(len(B),h-cap+cap*z)]for v,z in zip(r,u)])

def pred(i,p):
 x,y,h,cap,wx,wy,rot=p;W=crown(p);a=project(i,W);k=marks[i][4];edges=[]
 for U,V in zip(a[:-1],a[1:]):
  sel=(U[:,1]-k)*(V[:,1]-k)<=0;dd=V[:,1]-U[:,1];sel&=abs(dd)>1e-6
  if np.any(sel):edges.extend((U[sel,0]+(V[sel,0]-U[sel,0])*(k-U[sel,1])/dd[sel]).tolist())
 peak=project(i,np.array([x,y,h]));return np.r_[peak,(min(edges),max(edges))if edges else (peak[0],peak[0])]

def expr(p,rows):return np.array([pred(i,p)-marks[i][:4]for i in rows])
results=[]
for id in ('446943992','446933497','446933531'):
 w=next(w for w in root.findall('way')if w.get('id')==id);P=(np.array([nd[o.get('ref')]for o in w.findall('nd')])-center)*scale-O;P=P[:-1]if np.linalg.norm(P[0]-P[-1])<.01 else P;cent=P.mean(0)
 def penalty(p):
  # The peak may be near footprint edge but the crown must be plausible.
  W=crown(p)[0,:,:2];d=signed_dist(W,P);return np.r_[expr(p,tr).ravel(),np.maximum(-signed_dist(p[:2],P),0)*4,np.maximum(-d-3,0)*.8,(p[3]-18)/8,(p[4]-26)/12,(p[5]-22)/12]
 lo=[P.min(0)[0]-5,P.min(0)[1]-5,70,7,9,9,-np.pi/2];hi=[P.max(0)[0]+5,P.max(0)[1]+5,180,35,65,65,np.pi/2];fits=[]
 for rr in (-.8,0,.8):
  p0=np.clip([cent[0],cent[1],seed[1],18,27,22,rr],lo,hi);fits.append(least_squares(penalty,p0,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=100))
 p=min(fits,key=lambda v:np.linalg.norm(v.fun)).x;Rsv=expr(p,rv);T=expr(p,tr);o=dict(osmWay=id,params=p.tolist(),footprint=P.tolist(),trainingMedianPx=float(np.median(abs(T))),reserveMedianPx=float(np.median(abs(Rsv))),reserveWorstPx=float(abs(Rsv).max()),apexInsideM=float(signed_dist(p[:2],P)[0]),crownInsideM=float(np.min(signed_dist(crown(p)[0,:,:2],P))),trainingCount=len(tr),reserveCount=len(rv));results.append(o);print({k:v for k,v in o.items()if k not in ('params','footprint')},flush=True)
(R/'northern-peaked-roof-mapshape-private.json').write_text(json.dumps(dict(results=results,marks=marks),indent=2))

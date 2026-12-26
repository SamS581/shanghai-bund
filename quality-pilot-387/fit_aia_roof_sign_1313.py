"""Fit observed AIA roof signage to the measured façade 11 of the existing
mapped tower. Two close training photos; one whole untouched-color reserve
checks approximate geometry only, no reference pixel colors used for fit.
Letter shape and extrusion are visual estimates, not a trademark asset."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'aia-day-1294';G=json.load(open(p/'lot91-1227/intermediate-tower-1260-private.json'));V=np.array(G['footprint']);top=G['roofY'];Q={q['id']:q for q in json.load(open(d/'registration-1303-private.json'))};a=V[11];b=V[0];L=np.linalg.norm(b-a);t=(b-a)/L
O={'2945957902423397':[[428,126],[447,133],[447,141],[428,135]],'1917787306060604':[[428,84],[449,92],[449,102],[428,94]]}
CHECK={'1021388286913627':[[385,40],[408,49],[408,57],[385,48]]}
def pts(x):
 u0,u1,y0,y1=x;return np.array([[a[0]+u*t[0],y,a[1]+u*t[1]] for u,y in [(u0,y1),(u1,y1),(u1,y0),(u0,y0)]])
def project(P,q):
 z=(P-np.array(q['cameraWorldM']))@np.array(q['R']).T;U=z[:,:2]/z[:,2,None];f,k1,k2=q['cameraParameters'];r=(U*U).sum(-1);U*=1+(k1*r+k2*r*r)[:,None];return U*f*1024+[512,384]
def residual(x):
 ret=np.concatenate([(project(pts(x),Q[id])-np.array(uv)).ravel() for id,uv in O.items()])
 return np.r_[ret,max(0,4-(x[1]-x[0]))*5,max(0,1.3-(x[3]-x[2]))*5]
fit=least_squares(residual,[L*.50,L*.96,top-9.,top-.8],bounds=([0,L*.55,top-17,top-9],[L*.80,L-.10,top-1.,top]),loss='soft_l1',f_scale=2,max_nfev=500);x=fit.x;assert x[1]>x[0] and x[3]>x[2]
P=pts(x);rows=[];proof=Image.new('RGB',(1200,520),'#222');dr=ImageDraw.Draw(proof)
for i,(id,uv) in enumerate({**O,**CHECK}.items()):
 q=Q[id];pred=project(P,q);err=np.linalg.norm(pred-np.array(uv),axis=1);row={'sourceId':id,'role':'appearance-reserve geometry check only' if id in CHECK else 'train sign annotation','cornerMedianPx':float(np.median(err)),'cornerMaxPx':float(max(err))};rows.append(row)
 im=Image.open(d/(id+'.jpg')).convert('RGB').resize((1024,768));g=ImageDraw.Draw(im);g.line([tuple(z) for z in np.r_[pred,pred[:1]]],fill='lime',width=1);g.line([tuple(z) for z in uv+uv[:1]],fill='orange',width=1);l=max(0,int(pred[:,0].min())-25);r=min(1024,int(pred[:,0].max())+25);y0=max(0,int(pred[:,1].min())-20);y1=min(768,int(pred[:,1].max())+25);im=im.crop((l,y0,r,y1));im.thumbnail((395,480));im=im.resize((min(395,im.width*4),min(480,im.height*4)));proof.paste(im,(i*400,0));dr.text((i*400+3,485),row['role']+' | %.1f px'%row['cornerMedianPx'],fill='white')
rep={'face':11,'faceLengthM':float(L),'signWidthM':float(x[1]-x[0]),'signHeightM':float(x[3]-x[2]),'elevationLowM':float(x[2]),'elevationHighM':float(x[3]),'signAlongFaceM':[float(x[0]),float(x[1])],'worldCornersM':P.tolist(),'rows':rows,'acceptedGeometryCandidate':bool(max(z['cornerMedianPx'] for z in rows)<5.),'limits':'Two training photo manual sign quad estimates; one appearance reserve check, not full survey. Approximate physical letter shapes. Sign only on observed facade, no guessed opposite side.'}
(d/'roof-sign-1313-private.json').write_text(json.dumps(rep,indent=2));(d/'roof-sign-1313-public.json').write_text(json.dumps({k:v for k,v in rep.items() if k!='worldCornersM'},indent=2));proof.save(d/'roof-sign-1313-proof-private.jpg',quality=93);print(rep,flush=True)

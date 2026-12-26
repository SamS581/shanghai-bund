"""Register recent actual daytime Raffles perspective cameras using fixed
mapped tower silhouette rows, known West roof and distinct reserved rows.
No image color fitting. The source from 970... remains an appearance
reserve; geometric controls calibrate it only. Road imagery often occluded
and upper East roof cropped. Physically correct camera, bounded corrections."""
from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'aia-raffles-day-1287';Q={z['id']:z for z in json.load(open(d/'projection-views-1288-private.json'))};G=json.load(open(p/'lot91-1227/raffles-1246-private.json'));W,H=1024,768;top=float(G['topY']);base=-3.4
# x edges at image rows measured on actual 1024x768 contact grids.
# Fit upper clear rows where tower edges are visible; reserve lower rows
# and some vertical boundaries, not colors. Foreground white building
# occludes the East right edge after ~y=150.
O={
'1723556189437664':{'fit':[('east',60,377,469),('east',112,379,470),('west',95,499,568),('west',153,499,566)],'check':[('east',140,380,468),('west',220,500,564)],'westRoofY':46},
'1857562262337209':{'fit':[('east',60,375,464),('east',115,378,465),('west',112,492,559),('west',153,493,559)],'check':[('east',140,379,463),('west',205,493,557)],'westRoofY':65},
'970505165828839':{'fit':[('east',45,340,453),('east',100,343,455),('west',70,485,574),('west',145,485,572)],'check':[('east',125,345,456),('west',215,488,569)],'westRoofY':None}
}
def camera(q,a):
 R=Rotation.from_euler('xyz',a[:3],degrees=True).as_matrix()@np.array(q['R']);C=np.array(q['cameraWorldM'])+a[3:6];f,k1,k2=q['cameraParameters'];return C,R,f*(1+a[6]),k1,k2
def proj(q,P,a):
 C,R,f,k1,k2=camera(q,a);Z=(P-C)@R.T;uv=Z[:,:2]/np.maximum(Z[:,2,None],1e-5);r=(uv*uv).sum(-1);uv*=1+(k1*r+k2*r*r)[:,None];return uv*f*W+[W/2,H/2]
lev=np.linspace(base,top,100)
def edge(q,name,y,a):
 V=np.asarray(G[name]);P=np.stack(np.broadcast_arrays(V[:,0,None],lev[None,:],V[:,1,None]),-1);uv=proj(q,P.reshape(-1,3),a).reshape(len(V),len(lev),2);xs=[]
 for z in uv:
  by=z[:,1];ix=np.argsort(by)
  if by.min()<=y<=by.max():xs.append(np.interp(y,by[ix],z[ix,0]))
 if len(xs)<2:return np.array([9999.,9999.])
 return np.array([min(xs),max(xs)])
def roof(q,a):
 V=np.array(G['west']);P=np.column_stack([V[:,0],np.full(len(V),top),V[:,1]]);return proj(q,P,a)[:,1].min()
rows=[];proof=Image.new('RGB',(1536,800*len(O)),'#222');dr=ImageDraw.Draw(proof)
for i,(id,ob) in enumerate(O.items()):
 q=Q[id];assert q['role'] in ('train-candidate','holdout')
 def residual(a):
  out=np.concatenate([edge(q,n,y,a)-[l,r] for n,y,l,r in ob['fit']]).tolist()
  if ob['westRoofY'] is not None:out.append((roof(q,a)-ob['westRoofY'])*.7)
  return np.r_[out,a[:3]*2.5,a[3:6]*.55,a[6]*70]
 init=np.zeros(7); fit=least_squares(residual,init,bounds=([-4,-4,-3,-10,-4,-10,-.06],[4,4,3,10,4,10,.06]),loss='soft_l1',f_scale=3,max_nfev=500);a=fit.x
 def err(keys,x):return np.abs(np.concatenate([edge(q,n,y,x)-[l,r] for n,y,l,r in keys]))
 ef=err(ob['fit'],a);ec=err(ob['check'],a);old=err(ob['check'],init);C,R,f,k1,k2=camera(q,a)
 row={'id':id,'role':q['role'],'cameraWorldM':C.tolist(),'R':R.tolist(),'cameraParameters':[f,k1,k2],'adjustment':a.tolist(),'fitMedianPx':float(np.median(ef)),'checkRawMedianPx':float(np.median(old)),'checkRegisteredMedianPx':float(np.median(ec)),'checkErrorsPx':ec.tolist(),'accepted':bool(np.median(ec)<12 and np.median(ef)<8)}
 rows.append(row);print(id,q['role'],row['fitMedianPx'],row['checkRawMedianPx'],row['checkRegisteredMedianPx'],a,flush=True)
 im=Image.open(d/(id+'.jpg')).convert('RGB').resize((W,H));g=ImageDraw.Draw(im)
 for name,col in [('east','cyan'),('west','orange')]:
  V=np.asarray(G[name]);pp=np.stack(np.broadcast_arrays(V[:,0,None],np.linspace(base,top,50)[None,:],V[:,1,None]),-1)
  for z in proj(q,pp.reshape(-1,3),a).reshape(len(V),50,2):g.line([tuple(a) for a in z],fill=col,width=2)
 for name,y,l,r in ob['fit']:g.ellipse((l-3,y-3,l+3,y+3),fill='white');g.ellipse((r-3,y-3,r+3,y+3),fill='white')
 for name,y,l,r in ob['check']:g.ellipse((l-4,y-4,l+4,y+4),outline='lime',width=2);g.ellipse((r-4,y-4,r+4,y+4),outline='lime',width=2)
 proof.paste(im,(0,i*800));dr.text((1030,i*800+10),id+' '+q['role']+'\nfit '+str(round(row['fitMedianPx'],2))+'px\ncheck before '+str(round(row['checkRawMedianPx'],2))+' after '+str(round(row['checkRegisteredMedianPx'],2)),fill='white')
(d/'registration-1290-private.json').write_text(json.dumps(rows,indent=2));(d/'registration-1290-public.json').write_text(json.dumps({'rows':[{k:v for k,v in q.items() if k not in ['R','cameraWorldM','cameraParameters']} for q in rows],'limits':'Fixed OSM east and source-inferred west geometry; source silhouette control and independent reserved rows. Road imagery occlusion limits, no image colors used in fit.'},indent=2));proof.save(d/'registration-1290-proof-private.jpg',quality=94)

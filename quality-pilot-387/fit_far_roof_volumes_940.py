"""Fit physical pyramidal roof volume using multiple measured source
silhouette slopes and approximate roof shoulder evidence. Actual OSM
footprint fixes orientation and bounds; unobserved rear/lower estimates."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
d=Path('quality-pilot-387/west-far-towers-937');M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};R=json.load(open(d/'far-peaks-939-public.json'))['towers'];O=json.load(open(d/'osm-context-937-public.json'));nodes={q['id']:q for q in O['elements'] if q['type']=='node'}
def proj(k,X):
 q=M[k];v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;return v[...,:2]/v[...,2:]*q['focalPx']+np.array(q['imageSize'])/2
rows={}
for name,way in [('gold',292718781),('green',380339892)]:
 q=next(q for q in O['elements'] if q['type']=='way' and q['id']==way);P=np.array([[(nodes[i]['lon']-121.48613468143118)*95183.2,(31.239699856274573-nodes[i]['lat'])*111324.7] for i in q['nodes'][:-1]]);center=P.mean(0);vec=P[1]-P[0];A=vec/np.linalg.norm(vec);B=np.array([-A[1],A[0]]);extent=np.array([(P-center)@A,(P-center)@B]);wh=(extent.max(1)-extent.min(1))/2;mid=(extent.max(1)+extent.min(1))/2;center+=A*mid[0]+B*mid[1]
 apex=np.array(R[name]['roofWorldM']);E={int(k):v for k,v in R[name]['edges'].items()};train=R[name]['trainCameras'];reserve=[int(k) for k in R[name]['reservePx']]
 # Source roof base shoulder approximate on clearly unobscured views.
 shoulders={244:[461,441,558,440],256:[463,442,556,439],268:[460,444,563,443]} if name=='gold' else {256:[620,383,705,385],268:[621,386,716,389],280:[626,388,722,390]}
 # Fit a 4-sided volume with the observed peak, retaining footprint
 # orientation. 0.4–1.0 of main footprint is a conservative roof envelope.
 def corners(par):
  hy,fa,fb,da,db=par;c=center+da*A+db*B;y=apex[1]-hy
  return np.array([[*(c+i*wh[0]*fa*A+j*wh[1]*fb*B)[:1],y,(c+i*wh[0]*fa*A+j*wh[1]*fb*B)[1]] for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
 def metrics(k,par):
  a=proj(k,apex);b=proj(k,corners(par));L=b[np.argmin(b[:,0])];H=b[np.argmax(b[:,0])]
  slope=[float((L[1]-a[1])/(L[0]-a[0])),float((H[1]-a[1])/(H[0]-a[0]))]
  return a,L,H,slope
 def err(par,includeShoulder=True):
  out=[]
  for k in train:
   a,l,h,s=metrics(k,par);out.extend((np.array(s)-[E[k]['leftSlope'],E[k]['rightSlope']])*10.)
  if includeShoulder:
   for k,u in shoulders.items():
    if k in reserve:continue
    _,l,h,_=metrics(k,par);out.extend((np.r_[l,h]-u)*.20)
  return out+[par[3]*.06,par[4]*.06]
 fit=least_squares(err,[20 if name=='gold' else 15,.8,.8,0,0],bounds=([7,.35,.35,-8,-8],[35,1.,1.,8,8]),loss='soft_l1',f_scale=1.5).x
 Q=corners(fit);m=[]
 for k in reserve:
  _,l,h,s=metrics(k,fit);m.append({'station':k,'slopeAbsResidual':float(np.mean(np.abs(np.array(s)-[E[k]['leftSlope'],E[k]['rightSlope']])))})
 report={'osmWay':way,'name':q['tags'].get('name:en') or q['tags'].get('name'),'osmLevels':q['tags'].get('building:levels'),'footprintXZ':P.tolist(),'apexWorldM':apex.tolist(),'roofBaseCornersWorldM':Q.tolist(),'roofHeightM':float(fit[0]),'reserveSlopeResiduals':m,'mainBaseY':-3.4,'inferredMainBodyRoofY':float(Q[0,1]-1.5),'mainBodyFootprintXZ':P.tolist(),'limits':'Apex triangulated from actual images; roof base optimized from source slope and approximate shoulder marks, mapped footprint orientation. Lower mass and detailed roof profile inferred; actual independent testing required.'}
 rows[name]=report;print(name,report['roofHeightM'],report['reserveSlopeResiduals'],report['roofBaseCornersWorldM'])
 out=Image.new('RGB',(1440,220*((len(E)+5)//6)),'#222');dr=ImageDraw.Draw(out)
 for i,k in enumerate(E):
  im=Image.open(d/f'view-{k}.jpg');g=ImageDraw.Draw(im);u=proj(k,apex);v=proj(k,Q);g.line([tuple(x) for x in np.vstack([v,v[:1]])],fill='lime',width=1)
  for x in v:g.line([tuple(u),tuple(x)],fill='lime',width=1)
  im=im.crop((int(u[0]-100),int(u[1]-30),int(u[0]+100),int(u[1]+155))).resize((240,200));x=i%6*240;y=i//6*220;out.paste(im,(x,y+20));dr.text((x+3,y+2),f'{k}: {"reserved" if k in reserve else "train"}',fill='white')
 out.save(d/f'{name}-roof-volume-940-private.jpg',quality=93)
(d/'far-roof-volumes-940-public.json').write_text(json.dumps({'towers':rows,'license':'OpenStreetMap contributors ODbL for footprints; geometry informed by owner-authorized Mapillary training captures CC BY-SA4.0. No source imagery published.'},indent=2))

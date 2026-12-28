"""Visual-only curved roof canopy reconstruction from actual blue-roof
silhouettes. Existing scenic dock remains non-navigable. Fit training only,
independently compare held-out source widths/heights. Not construction data."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from scipy.ndimage import binary_erosion,binary_closing
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'southern-canopy-wide-source-camera-private.json'))};m={int(k):v for k,v in json.load(open(R/'south-dock-canopy-wide-roof-polygons-private.json')).items()};train=[i for i in m if cs[i]['part']=='training' and i!=84];reserved=[i for i in m if cs[i]['part']=='reserve'];obs={};colors={};sheet=Image.new('RGB',(800,len(m)*350),'#222');draw=ImageDraw.Draw(sheet)
for j,(i,q) in enumerate(m.items()):
 c=cs[i];im=Image.open(R/f'southern-canopy-wide-source-{c["part"]}{i}-private.jpg').convert('RGB');a=np.asarray(im).astype(np.float32)/255;obs[i]={};crop=im.crop((0,250,1400,850)).resize((800,330));sheet.paste(crop,(0,j*350+20));draw.text((3,j*350+4),str(i)+' '+c['part'],fill='white')
 for name,P in q.items():
  p=Image.new('L',im.size);d=ImageDraw.Draw(p);d.polygon([tuple(v)for v in P],fill=255);mask=np.asarray(p)>0;blue=((a[...,2]-a[...,0])>.075)&((a[...,1]-a[...,0])>.027)&(a[...,2]>.37)&(a[...,0]<.72);mask=binary_closing(mask&blue,iterations=3);ys,xs=np.where(mask)
  if len(xs)<500:continue
  # Quantile span discards isolated thin rails and small color detection errors.
  box=[float(np.quantile(xs,.008)),float(np.quantile(xs,.992)),float(np.quantile(ys,.008)),float(np.quantile(ys,.992))];obs[i][name]=box
  if i in train:colors.setdefault(name,[]).append(np.median(a[mask],axis=0).tolist())
  col='yellow'if name=='A'else 'lime';draw.rectangle((box[0]*800/1400,j*350+20+(box[2]-250)*330/600,box[1]*800/1400,j*350+20+(box[3]-250)*330/600),outline=col,width=2)
sheet.save(R/'southern-canopy-wide-arch-bbox-audit-private.jpg',quality=94)
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]
# Shape param: local curved arch sampled at multiple along/across locations.
def mesh(p):
 x,z,y,ln,wd,angle,rise=p;a=np.array([np.cos(angle),np.sin(angle)]);b=np.array([-a[1],a[0]]);u,v=np.meshgrid(np.linspace(-ln/2,ln/2,9),np.linspace(-wd/2,wd/2,17));xy=np.array([x,z])+u[...,None]*a+v[...,None]*b;Y=y+rise*np.maximum(0,1-(v/(wd/2))**2)**.8;return np.stack([xy[...,0],Y,xy[...,1]],-1)
def pred(i,p):
 a=project(i,mesh(p).reshape(-1,3));return np.array([max(0,a[:,0].min()),min(1399,a[:,0].max()),max(0,a[:,1].min()),min(849,a[:,1].max())])
out=[]
for name in ('A','B'):
 tr=[i for i in train if name in obs[i]];rv=[i for i in reserved if name in obs[i]];assert len(tr)>=3 and len(rv)==2
 def residual(p,rows):return np.array([pred(i,p)-obs[i][name] for i in rows])
 # A prior estimate from multiple source-box-center rays at plausible visual roof elevation.
 points=[]
 for i in tr:
  q=cs[i];l,r,t,b=obs[i][name];p=np.r_[(np.array([(l+r)/2,(t+b)/2])-q['principal'])/q['focalPx'],1.]@np.array(q['cameraFrame']);points.append(C[i]+(-4.3-C[i,1])/p[1]*p)
 med=np.median(points,axis=0)
 def cost(p):return np.r_[residual(p,tr).ravel(),(p[2]+4.3)/1.0,(p[3]-8.)/4.,(p[4]-4.5)/2.,max(0,p[4]-p[3]+.5)*5,(p[6]-.72)/.25]
 lo=[med[0]-18,med[2]-18,-7,6,3,-np.pi,.45];hi=[med[0]+18,med[2]+18,-2,15,6.3,np.pi,1.3];fits=[]
 for angle in (.4,1.0,1.6,2.2,-.6):
  q0=np.clip([med[0],med[2],-4.3,8.5,4.5,angle,.55],lo,hi);fits.append(least_squares(cost,q0,bounds=(lo,hi),loss='soft_l1',f_scale=8.,max_nfev=160))
 p=min(fits,key=lambda z:np.linalg.norm(z.fun)).x;T=residual(p,tr);V=residual(p,rv);o=dict(name=name,params=p.tolist(),trainingCount=len(tr),reserveCount=len(rv),trainingMedianPx=float(np.median(abs(T))),reserveMedianPx=float(np.median(abs(V))),reserveWorstPx=float(abs(V).max()),color=np.median(colors[name],axis=0).tolist(),limits='Color-mask bounding shape fit, occlusion and cropped partial views mean approximate unseen dimensions. Scenic roof only; static structure no walk extension.');out.append(o);print({k:v for k,v in o.items()if k!='params'},np.round(p,2),flush=True)
(R/'southern-canopy-wide-arch-fit-private.json').write_text(json.dumps(dict(results=out,observations=obs),indent=2))

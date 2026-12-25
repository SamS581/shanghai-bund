"""Training-only multi-view nine-window axes on the adjacent white historic
building. Derive an upright physical plane instead of assumed generic facade."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387/white-facade-front-707');M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};C=np.array([-57.,39.]);a0=-10.
# Coordinates tracked on the actual native training source images. Nine square
# top-floor openings and their corresponding tall upper-storey centers.
obs={
-10:[[(635,725),(636,775)],[(658,722),(659,773)],[(681,721),(682,771)],[(706,718),(707,769)],[(734,716),(735,767)],[(762,713),(762,764)],[(789,711),(790,761)],[(815,710),(815,760)],[(843,708),(842,757)]],
15:[[(614,720),(614,773)],[(644,718),(644,772)],[(675,717),(675,771)],[(706,716),(706,770)],[(737,715),(737,769)],[(769,714),(769,768)],[(801,713),(801,767)],[(833,713),(833,767)],[(864,712),(864,766)]],
40:[[(608,716),(607,770)],[(639,716),(638,771)],[(671,717),(669,772)],[(703,718),(701,773)],[(733,719),(731,774)],[(764,720),(762,775)],[(796,721),(794,776)],[(826,722),(824,777)],[(856,723),(854,778)]],
60:[[(620,710),(617,759)],[(650,712),(647,762)],[(679,714),(676,764)],[(707,716),(704,767)],[(733,718),(730,769)],[(760,720),(757,772)],[(788,722),(785,774)],[(814,724),(811,776)],[(840,725),(837,778)]]}
# Fit common window axis positions and two level heights; constrain plane
# orientation moderately since existing mapped front estimate is rough.
def xyz(x):
 a=np.deg2rad(x[0]);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);p=C+E*x[1];return np.array([[[*(p+N*n)[:1],y,(p+N*n)[1]] for y in x[11:13]] for n in x[2:11]])
def project(x,k):
 q=M[k];P=xyz(x);v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return (v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
def err(x,ks):return np.concatenate([(project(x,k)-np.array(obs[k])).ravel() for k in ks])
def fit(ks):return least_squares(lambda x:err(x,ks),np.r_[a0,0.,np.linspace(-13,13,9),19.,14.5],bounds=(np.r_[-40.,-25.,[-30.]*9,10.,4.],np.r_[20.,25.,[30.]*9,40.,30.]),loss='soft_l1',f_scale=3,max_nfev=600).x
x=fit(list(obs));e=np.linalg.norm(err(x,list(obs)).reshape(-1,2),axis=1);loo=[]
for k in obs:loo.extend(np.linalg.norm(err(fit([j for j in obs if j!=k]),[k]).reshape(-1,2),axis=1))
a=np.deg2rad(x[0]);rep={'centerXZ':(C+np.array([np.cos(a),np.sin(a)])*x[1]).tolist(),'orientationEastDeg':float(x[0]),'normalOffsetM':float(x[1]),'windowAxesAlongM':x[2:11].tolist(),'upperWindowCenterY':float(x[11]),'lowerWindowCenterY':float(x[12]),'medianFitPx':float(np.median(e)),'medianLeaveOneOutPx':float(np.median(loo)),'p90LeaveOneOutPx':float(np.percentile(loo,90)),'worldM':xyz(x).tolist(),'observations':obs,'limits':'Manual training-only landmark associations; approximate upright plane. Independent photo holdout to follow after geometry.'}
(p/'window-axes-708-private.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k not in ['worldM','observations']})
out=Image.new('RGB',(1200,850),'#222');dr=ImageDraw.Draw(out)
for i,k in enumerate(obs):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');d=ImageDraw.Draw(im);Q=project(x,k);U=np.array(obs[k])
 for u,v in zip(U.reshape(-1,2),Q.reshape(-1,2)):
  d.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white');d.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime',width=2);d.line((*u,*v),fill='yellow')
 im=im.crop((int(min(Q[...,0].min(),U[...,0].min())-45),int(min(Q[...,1].min(),U[...,1].min())-75),int(max(Q[...,0].max(),U[...,0].max())+45),int(max(Q[...,1].max(),U[...,1].max())+150)));im.thumbnail((590,400));xx=i%2*600;yy=i//2*425;out.paste(im,(xx,yy+20));dr.text((xx+5,yy+3),f'Native train {k}',fill='white')
out.save(p/'window-axes-708-overlay-private.jpg',quality=93)

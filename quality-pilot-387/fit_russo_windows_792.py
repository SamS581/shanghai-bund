"""Recover five upper opening axes and upright façade plane for Russo-Chinese
Bank from actual native dusk TRAIN views (not reference holdouts). The
geometry of arches, pilasters and cornice will be explicit physical detail."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'russo-front-792';S=p/'white-facade-front-707';M={int(q['key'].split('view-')[1]):q for q in json.load(open(S/'manifest.json'))['sources']};C=np.array([-62.,8.7]);obs={15:np.array([(1012,820),(1110,818),(1190,819),(1285,820),(1388,818)]),40:np.array([(982,833),(1053,833),(1118,833),(1185,832),(1254,833)]),60:np.array([(934,829),(987,828),(1033,827),(1082,826),(1134,825)])}
def xyz(a):
 angle=np.deg2rad(a[0]);E=np.array([np.cos(angle),np.sin(angle)]);N=np.array([np.sin(angle),-np.cos(angle)]);P=C+E*a[1]+N[None]*a[2:7,None];return np.stack([P[:,0],np.full(5,a[7]),P[:,1]],axis=1)
def project(a,k):
 v=(xyz(a)-np.array(M[k]['cameraWorldM']))@np.array(M[k]['rotationWorldToCamera']).T;K=M[k]['intrinsicsNormalized'];return(v[:,:2]/v[:,2:]*K[:2]+K[2:])*np.array(M[k]['imageSize'])
def err(a,ks):return np.concatenate([(project(a,k)-obs[k]).ravel() for k in ks])
def fit(ks):return least_squares(lambda a:err(a,ks),np.r_[-10.,0.,np.linspace(-11,11,5),12.],bounds=(np.r_[-40.,-20.,[-40.]*5,2.],np.r_[25.,20.,[40.]*5,30.]),loss='soft_l1',f_scale=3,max_nfev=500).x
a=fit(list(obs));e=np.linalg.norm(err(a,list(obs)).reshape(-1,2),axis=1);loo=[]
for k in obs:loo+=np.linalg.norm(err(fit([j for j in obs if j!=k]),[k]).reshape(-1,2),axis=1).tolist()
ang=np.deg2rad(a[0]);rep={'centerXZ':(C+np.array([np.cos(ang),np.sin(ang)])*a[1]).tolist(),'orientationEastDeg':float(a[0]),'windowAxesAlongM':a[2:7].tolist(),'upperWindowCenterY':float(a[7]),'worldM':xyz(a).tolist(),'trainingMedianPx':float(np.median(e)),'leaveOneViewOutMedianPx':float(np.median(loo)),'leaveOneViewOutP90Px':float(np.percentile(loo,90)),'limits':'Manual matched upper opening centers in three native training crops. Single common upright plane with inferred recess depth; reserve separate full-photo holdouts for render tests.'};(d/'window-axes-792-private.json').write_text(json.dumps(rep,indent=2));print(rep)
canvas=Image.new('RGB',(1500,500),(25,25,30));draw=ImageDraw.Draw(canvas)
for i,k in enumerate(obs):
 im=Image.open(S/f'view-{k}.jpg').convert('RGB');dr=ImageDraw.Draw(im);P=project(a,k)
 for u,v in zip(obs[k],P):
  dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=2);dr.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime',width=2)
 x0=max(0,int(P[:,0].min()-75));x1=min(im.width,int(P[:,0].max()+75));im=im.crop((x0,650,x1,1000));im.thumbnail((500,470));canvas.paste(im,(i*500,25));draw.text((i*500+10,6),f'TRAIN {k}',fill='white')
canvas.save(d/'window-792-proof-private.jpg',quality=90)

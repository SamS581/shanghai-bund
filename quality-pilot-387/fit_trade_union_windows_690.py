"""Fit actual art-deco Trade Union facade six central window axes in two
levels across four native training photos. No whole-photo holdout is used.
Shared upright plane; actual wall detail/rear shape still incomplete."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/trade-union-front-689');M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};q=next(q for q in json.load(open('release382/Full-scene/scene-manifest.json'))['historicTimeFacades']['rows'] if q['id']=='178405872');C=np.array(q['frontXZ']);a0=np.degrees(np.arctan2(q['eastNormalXZ'][1],q['eastNormalXZ'][0]))
obs={
-10:[[(700,725),(700,758)],[(716,724),(716,758)],[(748,718),(749,753)],[(767,716),(767,750)],[(797,713),(797,750)],[(812,711),(813,749)]],
15:[[(697,728),(697,768)],[(714,727),(714,766)],[(755,720),(755,766)],[(782,717),(782,765)],[(828,714),(828,760)],[(850,711),(850,759)]],
40:[[(688,726),(688,770)],[(714,725),(713,769)],[(762,724),(762,768)],[(795,723),(795,766)],[(851,721),(850,765)],[(878,720),(877,764)]],
60:[[(688,730),(688,775)],[(713,730),(713,774)],[(768,730),(768,774)],[(801,730),(802,775)],[(858,731),(859,775)],[(883,731),(884,776)]]}
def xyz(x):
 a=np.deg2rad(x[0]);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);p=C+E*x[1];return np.array([[[*(p+N*n)[:1],y,(p+N*n)[1]] for y in x[8:10]] for n in x[2:8]])
def project(x,k):
 q=M[k];P=xyz(x);v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return (v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
def err(x,ks):
 return np.concatenate([(project(x,k)-np.array(obs[k])).ravel() for k in ks])
def fit(ks):
 return least_squares(lambda x:err(x,ks),[a0,0,-10,-7,-2,2,7,10,18,13],bounds=([a0-20,-15,-30,-25,-15,-5,0,3,8,3],[a0+20,15,1,5,12,18,25,30,30,25]),loss='soft_l1',f_scale=3,max_nfev=500).x
x=fit(list(obs));e=np.linalg.norm(err(x,list(obs)).reshape(-1,2),axis=1);loo=[]
for k in obs:loo.extend(np.linalg.norm(err(fit([j for j in obs if j!=k]),[k]).reshape(-1,2),axis=1))
rep={'orientationEastDeg':float(x[0]),'normalOffsetM':float(x[1]),'windowAxesAlongM':x[2:8].tolist(),'upperWindowCenterY':float(x[8]),'lowerWindowCenterY':float(x[9]),'levelSpacingM':float(x[8]-x[9]),'medianFitPx':float(np.median(e)),'medianLeaveOneOutPx':float(np.median(loo)),'p90LeaveOneOutPx':float(np.percentile(loo,90)),'worldM':xyz(x).tolist(),'observations':obs,'limits':'Approximate actual window centers, shared wall plane; facade tower/raised columns require independent geometric measurements.'};(p/'window-axes-690-private.json').write_text(json.dumps(rep,indent=2));print(rep)
o=Image.new('RGB',(1000,650),'#222');D=ImageDraw.Draw(o)
for i,k in enumerate(obs):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');d=ImageDraw.Draw(im);Q=project(x,k);U=np.array(obs[k])
 for u,v in zip(U.reshape(-1,2),Q.reshape(-1,2)):
  d.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white');d.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime',width=2);d.line((*u,*v),fill='yellow')
 im=im.crop((int(Q[...,0].min()-45),int(Q[...,1].min()-130),int(Q[...,0].max()+45),int(Q[...,1].max()+75)));im.thumbnail((490,300));xx=i%2*500;yy=i//2*325;o.paste(im,(xx,yy+20));D.text((xx+5,yy+4),f'Actual train {k}',fill='white')
o.save(p/'window-axes-690-overlay-private.jpg',quality=94)

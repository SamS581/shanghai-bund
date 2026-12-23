"""Constrained relative-depth relief for the measured KartaView wall.
The grid is a regularized estimate from stereo inliers, not surveyed plant
geometry or a full photogrammetric scan. CC BY-SA 4.0; © Grab and KartaView Contributors.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
p=argparse.ArgumentParser();p.add_argument('alignment',type=Path);p.add_argument('fit',type=Path);p.add_argument('dense',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
c=json.loads(a.alignment.read_text())['models'][0]['localAlignment'];f=json.loads(a.fit.read_text());S=np.array(c['sourceCenter']);D=np.array(c['destinationCenter']);O=np.array(c['rotation']);sc=c['scaleM'];A=f['plane']['slope'];B=f['plane']['intercept'];q=f['rectification']
d=np.load(a.dense);v,u=np.where(d['valid']);dep=d['depth'][v,u];P=np.column_stack([u,v,np.ones(len(u))])@np.linalg.inv(d['K']).T*dep[:,None];w=((P-d['t'])@d['R']-S*sc)@O+D
r=w[:,0]-(A*w[:,2]+B);sel=(np.abs(r)<.63)&(w[:,2]>=q['zMin'])&(w[:,2]<=q['zMax'])&(w[:,1]>=q['yMin'])&(w[:,1]<=q['yMax'])
w=w[sel];r=r[sel];u=u[sel];v=v[sel]
W,H=64,12;z=(w[:,2]-q['zMin'])/(q['zMax']-q['zMin'])*(W-1);y=(w[:,1]-q['yMin'])/(q['yMax']-q['yMin'])*(H-1);zi=np.rint(z).astype(int);yi=np.rint(y).astype(int)
test=(u+3*v)%5==0
def grid(train):
 sums=np.zeros((H,W),'float32');weight=np.zeros((H,W),'float32')
 for i in range(H):
  for j in range(W):
   inds=train&(zi==j)&(yi==i)
   if inds.sum()>=2:sums[i,j]=np.median(r[inds]);weight[i,j]=min(1,inds.sum()/4)
 # Only local support, fade to flat beyond approximately two cells.
 num=cv2.GaussianBlur(sums*weight,(5,5),.86);den=cv2.GaussianBlur(weight,(5,5),.86)
 relief=np.clip(num/np.maximum(.001,den),-.24,.24)*np.clip(den/.28,0,1)
 edge=np.minimum.reduce([np.tile(np.clip(np.arange(W)/3,0,1),(H,1)),np.tile(np.clip((W-1-np.arange(W))/3,0,1),(H,1)),np.tile(np.clip(np.arange(H)[:,None]/2,0,1),(1,W)),np.tile(np.clip((H-1-np.arange(H))[:,None]/2,0,1),(1,W))])
 return relief*edge,weight
g,wt=grid(~test)
pred=cv2.remap(g.astype('float32'),z[test].astype('float32')[None],y[test].astype('float32')[None],cv2.INTER_LINEAR).ravel()
old=float(np.median(abs(r[test])));new=float(np.median(abs(r[test]-pred)));allG,weight=grid(np.ones(len(r),bool))
out={'license':'CC BY-SA 4.0','credit':'© Grab and KartaView Contributors','gridWidth':W,'gridHeight':H,'samples':len(r),'measuredCells':int((weight>0).sum()),'heldoutPixels':int(test.sum()),'flatMedianResidualM':old,'reliefMedianResidualM':new,'accepted':bool(new<old*.95),'rangeM':[float(allG.min()),float(allG.max())],'bounds':q,'centimetres':np.rint(allG*100).astype(int).flatten().tolist()}
a.output.write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='centimetres'})

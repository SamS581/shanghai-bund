"""Approximate canopy centers and extents from supported green aerial stereo points.
The output is an observed canopy estimate, not a survey of individual trunks."""
import numpy as np,json,sys
from scipy.ndimage import gaussian_filter,maximum_filter
from pathlib import Path
p=np.load(sys.argv[1]);reg=json.load(open('data/reconstruction/aerial-track.json'));d=p['depth'];K=p['K'];R=p['R'];t=p['t'];A=np.array(reg['A']);T=np.array(reg['T']);h,w=d.shape;yy,xx=np.indices((h,w));rays=np.stack([xx,yy,np.ones_like(xx)],2)@np.linalg.inv(K).T
xyz=((rays*d[:,:,None]-t)@R)@A.T*reg['scale']+T
rgb=p['rgb'].astype('float32');red,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2];geo=json.load(open('data/promenade-osm.json'));rows=np.array(geo['rows'])
west=np.interp(xyz[:,:,2],rows[:,0],rows[:,5])-5;east=np.interp(xyz[:,:,2],rows[:,0],rows[:,2])+2
valid=p['valid']&(xyz[:,:,0]>west)&(xyz[:,:,0]<east)&(xyz[:,:,2]>-220)&(xyz[:,:,2]<200)&(xyz[:,:,1]>-7)&(xyz[:,:,1]<25)
green=valid&(g>red+4)&(g>b+4)&(2*g-red-b>14)&(g>19)
P=xyz[green];xmin,zmin=-70,-220;nx,nz=155,420;ix=np.floor(P[:,0]-xmin).astype(int);iz=np.floor(P[:,2]-zmin).astype(int);ok=(ix>=0)&(ix<nx)&(iz>=0)&(iz<nz);counts=np.zeros((nz,nx));np.add.at(counts,(iz[ok],ix[ok]),1);sm=gaussian_filter(counts,2.8);peaks=(sm==maximum_filter(sm,size=11))&(sm>.65)
allp=xyz[valid&~green];records=[]
for y,x in sorted(zip(*np.where(peaks)),key=lambda q:-sm[q]):
 cx,cz=x+xmin+.5,y+zmin+.5;dis=np.linalg.norm(P[:,[0,2]]-[cx,cz],axis=1);pts=P[dis<6.5]
 d=np.linalg.norm(allp[:,[0,2]]-[cx,cz],axis=1);ground=allp[(d>5)&(d<12)&(allp[:,1]<4)];gnd=float(np.percentile(ground[:,1],35)) if len(ground)>15 else 0.
 top=float(np.percentile(pts[:,1],87));height=np.clip(top-gnd,3.5,15);radius=np.clip(np.percentile(dis[dis<6.5],80),2.5,6)
 records.append({'x':cx,'z':cz,'estimatedHeight':round(float(height),2),'radius':round(float(radius),2),'localGround':round(gnd,2),'canopySupport':int(len(pts)),'localGroundSupport':len(ground)})
out={'source':'v0.45 calibrated aerial stereo; changen chan / Pexels','greenSamples':int(green.sum()),'canopies':records,'warning':'RGB and depth peaks are approximate canopy groups, not botanically identified trees or surveyed trunks. Heights are local-relative estimates and may be biased by alignment.'}
Path('data/reconstruction/aerial-canopies.json').write_text(json.dumps(out,indent=2)+'\n');print('Green samples',int(green.sum()),'peaks',len(records))

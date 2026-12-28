"""Triangulate real far stair guard corners from three training landward
photos. Fit a bounded upper-promenade patch before that real barrier using
independent grey pavement masks at the measured base height. No scene or
navigation changes; do not infer unsupported stair opening."""
import numpy as np,cv2,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];G=np.load(R/'northern-lawn-landward-support-private.npz');F,N,base=G['F'],G['N'],G['base'];M=json.loads((R/'northern-landward-stair-rail-marks-private.json').read_text());rows=[54,55,56];fit={}
for k in ('topLeft','topRight','baseLeft','baseRight'):
 H=np.zeros((3,3));b=np.zeros(3);obs=[]
 for i,r in M.items():
  i=int(i);uv=np.array(r[k])/r['scale']+np.array(r['crop'][:2]);d=np.r_[(uv-K[:2,2])/K[0,0],1]@A;d/=np.linalg.norm(d);B=np.eye(3)-np.outer(d,d);H+=B;b+=B@C[i];obs.append((i,uv))
 p=np.linalg.solve(H,b);e=[]
 for i,uv in obs:
  d=(p-C[i])@A.T;z=d[:2]/d[2]*K[0,0]+K[:2,2];e.append(float(np.linalg.norm(z-uv)))
 rel=p[[0,2]]-base;fit[k]={'point':p.tolist(),'residualsPx':e,'along':float(rel@F),'cross':float(rel@N),'height':float(p[1])}
left,right=fit['baseLeft'],fit['baseRight'];t0,t1=right['along'],left['along'];sp=.18;tt=np.arange(t0-.05,t1+.05,sp);nn=np.arange(2.5,max(left['cross'],right['cross'])+.1,sp);t,n=np.meshgrid(tt,nn,indexing='ij');XZ=base+t[...,None]*F+n[...,None]*N
nrail=np.interp(t,[t0,t1],[right['cross'],left['cross']]);ground=np.interp(t,[t0,t1],[right['height'],left['height']]);P=np.stack([XZ[...,0],ground,XZ[...,1]],-1);sup=np.zeros(t.shape,int);vis=np.zeros(t.shape,int)
for i in rows:
 im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'))[...,::-1].astype(np.float32)/255;r,g,b=im.transpose(2,0,1);l=im@np.array([.2126,.7152,.0722]);h,w=l.shape;y,x=np.indices(l.shape);zone=(y>h*.49)&(y<h*.96);m=zone&((im.max(2)-im.min(2))<.18)&(l>.19)&(l<.85);m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))>0
 d=(P-C[i])@A.T;uv=np.rint(d[...,:2]/np.maximum(d[...,2,None],1e-5)*K[0,0]+K[:2,2]).astype(int);x,y=uv.transpose(2,0,1);ok=(d[...,2]>1)&(x>=0)&(x<w)&(y>=0)&(y<h);u=np.clip(x,0,w-1);v=np.clip(y,0,h-1);sup+=ok&m[v,u];vis+=ok&zone[v,u]
# Do not move any route. Source guard imposes far boundary; only 2+ separate
# grey pavement votes with at least 2 visible views, not a complete polygon.
occ=(n<nrail-.10)&(sup>=2)&(vis>=2)&(sup>=vis*.66);pts=P[occ]
np.savez_compressed(R/'northern-landward-upper-deck-source-support-private.npz',points=pts,occupancy=occ,gridXZ=XZ,ground=ground,tt=tt,nn=nn,F=F,N=N,base=base,spacing=sp,sourceSupport=sup,railCross=nrail)
(R/'northern-landward-stair-rail-fit-private.json').write_text(json.dumps(fit,indent=2));pub={'limits':'Approximate actual far stair rail 3-view endpoints, source photos opaque/crowded; measured base height and distinct grey pavement votes constrain possible upper-deck patch. Inferred surface, not complete staircase or actual route.','endpointMedianReprojectionPx':{k:float(np.median(v['residualsPx']))for k,v in fit.items()},'railTopSpanM':float(np.linalg.norm(np.array(fit['topLeft']['point'])-np.array(fit['topRight']['point']))),'railHeightsM':[fit['topLeft']['height']-left['height'],fit['topRight']['height']-right['height']],'baseHeightDifferenceM':abs(left['height']-right['height']),'candidateAreaM2':float(occ.sum()*sp*sp),'threeViewSupportedCells':int(np.sum(occ&(sup>=3)))}
(R/'northern-landward-upper-deck-source-support-public.json').write_text(json.dumps(pub,indent=2));print(pub)

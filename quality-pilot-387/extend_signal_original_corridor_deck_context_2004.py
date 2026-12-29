"""Extend the pilot's geometry-only context to adjacent qualified source
ground and fence sections. Preserve 40 m observed texture region; beyond
its bounds use the native physical stone fallback, not invented source color.
Lateral completion between source sections is explicitly inferred."""
import json,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'original-corridor-deck-pilot-private.json'));P=json.load(open(R/'original-corridor-pose-split-private.json'))['poses'];F=json.load(open(R/'original-corridor-ground-section-fits-private.json'))['sections'];L=json.load(open(R/'original-corridor-rail-clusters-private.json'));sel=[q for q in F if 6<=q['poseRow']<=30];rails=[q for q in L if 6<=q['row']<=30];assert len(sel)>=6 and len(rails)>=5
C=np.array([q['cameraLocalM']for q in P])[:,[0,2,1]]*[1,-1,1];st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))];s0=D['stationStart'];textureEnd=D['stationEnd'];s1=sel[-1]['station'];length=s1-s0;stations=np.array([q['station']for q in sel]);centerZ=np.array([q['plane'][2]for q in sel]);crossSlope=np.array([q['plane'][1]for q in sel]);railStations=np.array([q['station']for q in rails]);railSide=np.array([q['sideM']for q in rails]);landStations=np.r_[stations[0],textureEnd,stations[3:]];landWidth=np.r_[9.,9.,[max(5.,q['right']) for q in sel[3:]]]
ss=np.linspace(s0,s1,int(np.ceil(length/.5))+1);yy=np.linspace(0,1,31);S,Y=np.meshgrid(ss,yy,indexing='ij')
def route(s):
 x=np.interp(s,st,C[:,0]);y=np.interp(s,st,C[:,1]);d=1.5;dx=np.interp(np.minimum(s+d,st[-1]),st,C[:,0])-np.interp(np.maximum(s-d,0),st,C[:,0]);dy=np.interp(np.minimum(s+d,st[-1]),st,C[:,1])-np.interp(np.maximum(s-d,0),st,C[:,1]);n=np.maximum(np.hypot(dx,dy),1e-8);u=np.stack([-dy/n,dx/n],-1);c=np.stack([x,y],-1);z=np.interp(s,stations,centerZ);slope=np.interp(s,stations,crossSlope);left=np.interp(s,railStations,railSide)-.28;right=np.interp(s,landStations,landWidth)
 return c,u,z,slope,left,right
c,u,z,slope,left,right=route(S);side=left+Y*(right-left);XY=c+side[...,None]*u;H=z+side*slope;V=np.concatenate([XY,H[...,None]],-1);n,m=V.shape[:2];faces=[]
for i in range(n-1):
 for j in range(m-1):faces.append([i*m+j,i*m+j+1,(i+1)*m+j+1,(i+1)*m+j])
uv=np.stack([(S-s0)/D['lengthM'],1-Y],-1);metric=np.stack([S-s0,side-left],-1);c,u,z,slope,left,right=route(ss);rs=left+.28;rail=np.c_[c+rs[:,None]*u,z+rs*slope];shore=np.c_[c+left[:,None]*u,z+left*slope];landedge=np.c_[c+right[:,None]*u,z+right*slope]
D.update(stationEnd=s1,physicalContextLengthM=float(length),observedAtlasLengthM=D['lengthM'],geometrySections=len(sel),vertices=V.reshape((-1,3)).tolist(),faces=faces,uv=uv.reshape((-1,2)).tolist(),metricUV=metric.reshape((-1,2)).tolist(),rail=rail.tolist(),shore=shore.tolist(),landedge=landedge.tolist(),limits=D['limits']+' Additional adjacent geometry uses qualified source section planes and bounded inferred landward widths; 40 m source atlas only, beyond it native fallback stone.')
(R/'original-corridor-deck-context-pilot-private.json').write_text(json.dumps(D,separators=(',',':')));print('geometry context meters',length,'atlas meters',D['observedAtlasLengthM'],'sections',len(sel),flush=True)

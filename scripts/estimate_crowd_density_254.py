"""Estimate anonymous aggregate pedestrian occupancy, never identify/track
any real person. Component feet and height plausibility from privacy-blurred
training panoramas only; density and transverse lane distribution are approximate."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
r=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));poses=json.load(open('capture/poses.json'))['poses'];C=np.array([p['pose']['cameraLocalM'] for p in r['views']]);C=C[np.argsort(C[:,2])];lo,hi=C[0,2],C[-1,2]
def center(z):return np.interp(z,C[:,2],C[:,0])
def ground(x,z):
 a,b,c=r['ground']['planeYXZ'];y=a*x+b*z+c
 for band in r['ground'].get('planeBands',[]):
  a,b,c=band['planeYXZ'];lo,hi=band['blendZ'];v=np.clip((z-lo)/(hi-lo),0,1);w=v*v*(3-2*v);y=y*(1-w)+(a*x+b*z+c)*w
 return y
def edge(z):
 for k,cond in [('railNorthExtension',lambda n:z<n[-1]['zM']),('railExtension',lambda n:z>12)]:
  ns=r.get(k,{}).get('nodes');
  if ns and cond(ns):return center(z)+max(3.5,np.interp(z,[q['zM'] for q in ns],[q['offsetM'] for q in ns]))
 n=r['rail']['xAtZMinus64']+r['rail']['dxDz']*(z+64);o=11.8+(z+63.9)*.045;v=np.clip((-z-58)/14,0,1);w=v*v*(3-2*v);return (1-w)*o+w*n
def ray(u,v,w,h,Q):
 az=2*np.pi*(u+.5)/w;el=(.5-(v+.5)/h)*np.pi
 return np.array([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)])@Q.T
rows=[]
for p in poses:
 if p['role']!='train':continue
 c=np.array(p['cameraLocalM']);Q=np.array(p['rotationCameraToWorld']);lab=np.asarray(Image.open(Path('capture/train')/(p['id']+'-labels.png')));h,w=lab.shape;num,L,stats,_=cv2.connectedComponentsWithStats(np.uint8(lab==11))
 local=[]
 for j in range(1,num):
  x,y,ww,hh,area=stats[j]
  if area<25 or hh<13 or hh>h*.65 or ww>hh*1.5 or x<2 or x+ww>w-2:continue
  yy,xx=np.where(L[y:y+hh,x:x+ww]==j);bot=yy>=hh-3;top=yy<=2
  if not bot.any() or not top.any():continue
  foot=ray(x+np.median(xx[bot]),y+hh-1,w,h,Q);head=ray(x+np.median(xx[top]),y,w,h,Q)
  if foot[1]>-.018:continue
  d=(ground(c[0],c[2])-c[1])/foot[1]
  for _ in range(4):
   pos=c+d*foot;d=(ground(pos[0],pos[2])-c[1])/foot[1]
  if not 1.0<d<20:continue
  pos=c+d*foot;xd,zd=pos[0],pos[2]
  if abs(zd-c[2])>8 or zd<lo or zd>hi:continue
  lane=xd-center(zd)
  if lane<-5.5 or xd>edge(zd)-.20:continue
  # Estimate own component vertical extent at the ground distance; reject cars,
  # fragments, merged wide silhouettes, and far occlusions.
  horizontal=d*np.linalg.norm(foot[[0,2]]);ht=c[1]+horizontal*head[1]/max(np.linalg.norm(head[[0,2]]),.01)-pos[1]
  if not .65<ht<2.45:continue
  local.append(lane)
 rows.append({'z':float(c[2]),'count':len(local),'lanes':local})
# Aggregate density only, no per-person positions, IDs, images or trajectories.
bands=[]
for z0 in np.arange(lo,hi,20):
 a=[q for q in rows if z0-8<=q['z']<z0+28];counts=[q['count'] for q in a];lanes=np.concatenate([q['lanes'] for q in a]) if a else np.array([])
 if not len(counts):continue
 med=float(np.median(counts));hist=np.histogram(lanes,bins=[-5.5,-2.5,-.5,1.5,3.5,12])[0]
 bands.append({'zStartM':float(z0),'zEndM':float(min(z0+20,hi)),'views':len(a),'medianDetectedPer16M':med,'p75DetectedPer16M':float(np.quantile(counts,.75)),'transverseBinsM':[-5.5,-2.5,-.5,1.5,3.5,12],'fractionByBin':(hist/max(1,hist.sum())).tolist(),'conservativeDensityPerM':float(np.clip(med/16,.1,2.0))})
report={'source':'Privacy-blurred Mapillary training panoramas, aggregate anonymous semantic detections only. andreymaznyak CC BY-SA 4.0','views':len(rows),'medianDetectedPer16M':float(np.median([q['count'] for q in rows])),'maxDetectedPer16M':max(q['count'] for q in rows),'bands':bands,'limits':'Partial occluded/merged components are missed; counts are lower bounds, not actual persons or trajectories. Captured ground position estimates are discarded after band aggregation.'};json.dump(report,open('crowd-density-254.json','w'),indent=2);print({k:v for k,v in report.items() if k!='bands'},flush=True);print([(round(b['zStartM']),b['medianDetectedPer16M'],round(b['conservativeDensityPerM'],2)) for b in bands])

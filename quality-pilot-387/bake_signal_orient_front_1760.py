"""Fixed upper wall atlas from four native training cameras; no reserve colors.
Photo-constrained upper geometry uses shared cornice plane, not asserted survey.
Conservative color agreement + source-only silhouette mask rejects trees/sky.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');B=J/'signal-south-orient-hotel-1759';O=J/'signal-orient-atlas-1760';O.mkdir(exist_ok=True)
a=json.load(open(B/'orient-context-public.json'));f=json.load(open(B/'orient-fit-refined-public.json'));P=np.array(a['actual_polygon_xz']);center=P.mean(0)
U=P.copy()
for i,k in [(9,'main_cornice_south_tip'),(10,'main_cornice_bend'),(11,'main_cornice_front_corner'),(0,'main_cornice_north_tip')]:
 pt=np.array(f['corniceSharedPlane']['features'][k]['worldXYZ'])[[0,2]]
 U[i]=pt+(center-pt)/np.linalg.norm(center-pt)*.5
def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
for i in range(len(U)):
 for j in range(i+2,len(U)):
  if i==0 and j==len(U)-1:continue
  a0,b0=U[i],U[(i+1)%len(U)];c0,d0=U[j],U[(j+1)%len(U)]
  assert not(cross(a0,b0,c0)*cross(a0,b0,d0)<0 and cross(c0,d0,a0)*cross(c0,d0,b0)<0)
assert abs(np.sum(U[:,0]*np.roll(U[:,1],-1)-U[:,1]*np.roll(U[:,0],-1)))>100
H=f['corniceSharedPlane']['heightY'];train=[63,64,67,68];cams={x['row']:x for x in a['views']}
# The masks lie conservatively within the visible stone/upper-window region, away from lower trees.
polys={63:[(448,346),(481,321),(521,319),(679,329),(682,443),(622,451),(570,455),(515,461),(450,465)],
64:[(445,344),(479,319),(521,317),(683,325),(687,441),(624,450),(570,451),(515,458),(446,463)],
67:[(435,336),(476,311),(521,310),(696,321),(701,437),(649,440),(589,449),(526,454),(438,458)],
68:[(435,334),(475,309),(521,308),(700,318),(705,437),(646,437),(590,445),(527,451),(438,453)]}
imgs={};masks={}
for i in train:
 im=Image.open(B/f'source{i}-orient-private.jpg').convert('RGB');imgs[i]=np.asarray(im,float);m=Image.new('L',im.size);ImageDraw.Draw(m).polygon(polys[i],fill=1);masks[i]=np.asarray(m,float)
def project(i,V):
 q=cams[i];C=np.array(q['C']);d=np.array(q['target'])-C;d/=np.linalg.norm(d);r=np.cross(d,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,d);v=V-C;z=v@d
 return (q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z
results=[]
for i,j in [(9,10),(10,11),(11,0)]:
 start,end=U[i],U[j];edge=end-start;L=np.linalg.norm(edge);e=edge/L;n=np.array([e[1],-e[0]])*np.sign(np.sum(U[:,0]*np.roll(U[:,1],-1)-U[:,1]*np.roll(U[:,0],-1)))
 zlo=35.;zhi=H-1.0;W=max(40,round(L*6));HH=round((zhi-zlo)*6)
 xx,yy=np.meshgrid((np.arange(W)+.5)/W,(np.arange(HH)+.5)/HH);xz=start+xx[...,None]*edge+n*.10;V=np.stack([xz[:,:,0],zhi-yy*(zhi-zlo),xz[:,:,1]],-1)
 samples=[];valid=[]
 for r in train:
  x,y=project(r,V);im=imgs[r];mask=map_coordinates(masks[r],(y,x),order=0,mode='constant',cval=0)>.5;c=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='constant',cval=0)for k in range(3)],-1)
  # Reject clear foliage or sky hues; dark glass can remain if corroborated.
  green=(c[:,:,1]>c[:,:,0]*1.18+5)&(c[:,:,1]>c[:,:,2]*1.18+5);sky=(c[:,:,2]>c[:,:,0]*1.22+18)&(c[:,:,2]>125)
  mask &= ~(green|sky)
  samples.append(c);valid.append(mask)
 C=np.stack(samples);M=np.stack(valid);X=np.where(M[...,None],C,np.nan)
 with np.errstate(invalid='ignore'):
  med=np.nanmedian(X,axis=0)
 dif=np.nanmean(np.abs(X-med),axis=-1);agree=M&(dif<18.)
 cnt=np.sum(agree,axis=0);rgb=np.nansum(np.where(agree[...,None],C,0),axis=0)/np.maximum(cnt[...,None],1);valid=cnt>=3
 alpha=np.clip(gaussian_filter(valid.astype(float),.75),0,1)*valid
 rgba=np.dstack([np.clip(rgb,0,255),alpha*255]).astype('uint8');rgba[~valid,:3]=0
 fn=f'orient-wall-{i}-{j}-private.png';Image.fromarray(rgba).save(O/fn)
 def v(x,z):return [float(x[0]),float(z),float(x[1])]
 results.append({'edge':[i,j],'resolution':[W,HH],'supportedTexels':int(valid.sum()),'totalTexels':int(valid.size),'quadXYZ':[v(start+n*.10,zlo),v(end+n*.10,zlo),v(end+n*.10,zhi),v(start+n*.10,zhi)],'texturePrivateFile':fn})
out={'limits':'Training-only conditional façade planes, upper footprint adjusted to shared cornice image corner fit; mapped base retained. 3/4 agreeing native color views, conservative source masks, no reserve colors. Uses fixed world surfaces, not viewer-facing projection.','upperPolygonXZ':U.tolist(),'trainingRows':train,'trainingMasks':polys,'corniceY':H,'wallAtlases':results}
(O/'orient-atlas-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

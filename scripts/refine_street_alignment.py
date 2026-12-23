"""Tie the extended street capture to geographic façade planes.
Keep the original Customs anchor, then use measured sparse masonry points
at three named historic buildings. Hold out No.6 before final refit."""
import argparse,json,base64,gzip
from pathlib import Path
import numpy as np,pycolmap as c
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('old',type=Path);p.add_argument('south',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
old=json.load(open(a.old));south=json.load(open(a.south));r=c.Reconstruction(str(a.sfm));lookup={im.name:im for im in r.images.values() if im.has_pose}
A=np.array(south['similarity_rotation']);T=np.array(south['similarity_translation']);s=south['similarity_scale'];anchor=np.array([-54.,119.2])
# Visible masonry ROIs and mapped east-facing OSM façade segment centers,
# bearings, lengths. Static features on No.9, No.7, No.6 independently
# establish cross-track location and reduce accumulated yaw/scale drift.
sets={
 'No. 9 China Merchants':('c0011.jpg',(670,0,950,340),[-25.23,254.775,.3136684],21.52),
 'No. 7 Bangkok Bank':('c0061.jpg',(480,100,900,526),[-6.09,288.25,.4266840],29.29),
 'No. 6 Commercial Bank':('c0091.jpg',(210,100,920,530),[5.935,327.49,.4252638],32.16)}
rng=np.random.default_rng(2026);controls=[]
for name,(frame,box,target,length) in sets.items():
 im=lookup[frame];x1,y1,x2,y2=box;P=[]
 for pt in im.points2D:
  if not pt.has_point3D():continue
  x,y=pt.xy
  if x1<x<x2 and y1<y<y2:
   world=r.points3D[pt.point3D_id].xyz@A.T*s+T
   if 0<world[1]<35:P.append(world)
 P=np.array(P);best=None
 for _ in range(1000):
  x,y=P[rng.choice(len(P),2,replace=False)][:,[0,2]];v=y-x
  if np.linalg.norm(v)<1:continue
  n=np.array([v[1],-v[0]])/np.linalg.norm(v);off=-n@x;err=abs(P[:,[0,2]]@n+off);count=int((err<.22).sum())
  if best is None or count>best[0]:best=(count,n,off)
 cnt,n,off=best;pts=P[abs(P[:,[0,2]]@n+off)<.22]
 controls.append({'name':name,'frame':frame,'box':box,'target':target,'length':length,'points':pts[:,[0,2]],'inliers':cnt,'candidates':len(P)})
def rot(theta):
 co,si=np.cos(theta),np.sin(theta);return np.array([[co,si],[-si,co]])
def pred(v,p):theta,scale=v;return (p-anchor)@rot(theta).T*scale+anchor
def residual(v,rec):
 p=pred(v,rec['points']);x,z,b=rec['target'];n=np.array([np.cos(b),-np.sin(b)]);g=np.array([x,z]);d=(p-g)@n;along=(p-g)@np.array([np.sin(b),np.cos(b)]);return d,along
def objective(v,recs):
 o=[]
 for g in recs:
  d,along=residual(v,g);o.extend(d/np.sqrt(len(d)));o.append(max(0,abs(np.median(along))-g['length']/2)*.7)
 return np.r_[o,(v[1]-1)*12]
fit=least_squares(lambda v:objective(v,controls[:2]),[-.15,.9],bounds=([-.35,.7],[.15,1.3]),loss='soft_l1',f_scale=1)
holdout=controls[2];holdoutBefore=float(np.median(abs(residual([0,1],holdout)[0])));holdoutAfter=float(np.median(abs(residual(fit.x,holdout)[0])))
fit=least_squares(lambda v:objective(v,controls),fit.x,bounds=([-.35,.7],[.15,1.3]),loss='soft_l1',f_scale=1)
theta,scale=fit.x;co,si=np.cos(theta),np.sin(theta);Y=np.array([[co,0,si],[0,1,0],[-si,0,co]]);G=np.array([anchor[0],0,anchor[1]])
def corrected(P):return (P-G)@Y.T*scale+G
def unpack(v,key,dtype):return np.frombuffer(gzip.decompress(base64.b64decode(v[key])),dtype=dtype).reshape(-1,3)
points=[];colors=[]
for v in (old,south):
 x=unpack(v,'positionsGzipCM','<i2')*.01+np.array(v['datum']);col=unpack(v,'colorsGzipRGB','uint8');points.append(corrected(x));colors.append(col)
w=np.concatenate(points);rgb=np.concatenate(colors);# collapse duplicate overlap within 15 cm voxels
_,ii=np.unique(np.rint(w/.15).astype(np.int32),axis=0,return_index=True);w,rgb=w[ii],rgb[ii]
keep=(w[:,0]>-180)&(w[:,0]<190)&(w[:,1]>-8)&(w[:,1]<110)&(w[:,2]>30)&(w[:,2]<460);w,rgb=w[keep],rgb[keep]
datum=np.array([-45.,0.,225.]);q=np.rint((w-datum)*100).astype('<i2')
def pack(v):return base64.b64encode(gzip.compress(v.tobytes(),mtime=0)).decode()
views=[];seen=set()
for block in (old,south):
 for v in block['views']:
  if v['name'] in seen:continue
  seen.add(v['name']);views.append({'name':v['name'],'camera':corrected(np.array(v['camera'])).tolist(),'forward':(Y@np.array(v['forward'])).tolist(),'up':(Y@np.array(v['up'])).tolist()})
views.sort(key=lambda x:x['name']);positions=np.array([v['camera'] for v in views])
registration={'yawCorrectionDegrees':float(np.degrees(theta)),'scaleCorrection':float(scale),'anchor':G.tolist(),'holdout':holdout['name'],'holdoutBeforeM':holdoutBefore,'holdoutAfterM':holdoutAfter,'controls':[{'name':g['name'],'frame':g['frame'],'inliers':g['inliers'],'candidates':g['candidates'],'beforeMedianM':float(np.median(abs(residual([0,1],g)[0]))),'afterMedianM':float(np.median(abs(residual(fit.x,g)[0])))} for g in controls]}
out={'source':old['source'],'registered':len(views),'registered_extended':south['registered_extended'],'points':old['points']+south['points'],'display_points':len(w),'reprojection_px':south['reprojection_px'],'shared':south['shared'],'holdout_median_m':south['holdout_median_m'],'extended_path_length_m':float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),'incrementalSourceLengthM':float((old['extended_path_length_m']+south['extended_path_length_m'])*scale),'bounds_m':[positions.min(0).tolist(),positions.max(0).tolist()],'datum':datum.tolist(),'positionsGzipCM':pack(q),'colorsGzipRGB':pack(rgb.astype('uint8')),'views':views,'registration':registration,'southCorrectedScale':s*scale,'southCorrectedRotation':(Y@A).tolist(),'southCorrectedTranslation':corrected(T).tolist(),'warning':'Mapped façade controls improve cross-track drift; these are approximate OSM positions, not surveyed reference points. The held-out facade was used only after the initial fit check. Visible sparse point cloud is deduplicated, not a complete dense surface.'}
a.out.write_text(json.dumps(out,separators=(',',':'))+'\n');print({k:v for k,v in out.items() if k not in ['positionsGzipCM','colorsGzipRGB','views']})

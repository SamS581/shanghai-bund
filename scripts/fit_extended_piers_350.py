"""Fit actual pier faces and vertical lamp mounts in three new visible
southern training-photo windows. Occluded corners are deliberately absent.
Known common stone shape, but front geometry and mounts are fitted anew."""
import json, numpy as np, cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
from learn_native_rail_evidence_339 import ground
cv2.setNumThreads(1)
out=Path('extended-piers-350');out.mkdir(exist_ok=True)
# Two bins obstruct lower front-right: only label visible front/cap geometry.
obs={
'A':{'TL':[(0,1147,370),(1,900,393),(2,33,443)],'TR':[(1,1035,387),(2,210,435)],'BL':[(0,1128,451),(1,883,477)],'mount':[(0,1190,354),(1,959,377),(2,126,424)],'backL':[(0,1131,353),(1,882,378),(2,24,429)]},
'B':{'TL':[(1,947,368),(2,337,388)],'TR':[(1,1068,361),(2,470,381),(3,113,416)],'BL':[(2,350,471)],'mount':[(1,1000,353),(2,398,371),(3,33,407)],'backL':[(1,925,351),(2,326,370)]},
'C':{'TL':[(0,1095,389),(1,918,462),(2,605,520)],'TR':[(0,1198,375),(1,1046,440),(2,784,488)],'BL':[(0,1069,474),(1,894,559),(2,606,626)],'BR':[(0,1172,452),(1,1008,532),(2,774,590)],'mount':[(0,1131,370),(1,967,435),(2,688,487)],'backL':[(0,1060,375),(1,884,438),(2,594,484)]}}
shade={'A':[(1,1055,65)],'B':[(1,1091,67),(2,340,75)],'C':[(1,1093,65),(2,718,62)]}
shadeAnchor={'A':29.38,'B':70.43,'C':161.55}
oldLamps=[]
for file in ('mapillary-far-south-lamps','mapillary-next-south-lamps'):
 oldLamps+=json.load(open('bund-progress/data/reconstruction/'+file+'.json'))['fixtures']
models=[]
for tag in 'ABC':
 root=Path('near-rail-pier-350-'+tag);V=json.load(open(root/'views.json'))
 def ray(o):
  i,u,v=o;q=V[i];fx,fy,cx,cy=q['intrinsics'];R=np.array(q['rotationWorldToCamera']);d=R.T@np.array([(u-cx)/fx,(v-cy)/fy,1]);return np.array(q['cameraWorldM']),d/np.linalg.norm(d)
 def tri(oo):
  A=np.zeros((3,3));b=np.zeros(3)
  for o in oo:
   C,d=ray(o);M=np.eye(3)-np.outer(d,d);A+=M;b+=M@C
  return np.linalg.solve(A,b)
 def project(P,i):
  q=V[i];p=np.array(q['rotationWorldToCamera'])@(np.array(P)-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsics'];return np.array([p[0]/p[2]*fx+cx,p[1]/p[2]*fy+cy])
 def coords(q):
  x,z,theta,w,h,dep,mountDepth,mountAlong=q;t=np.array([np.sin(theta),0,np.cos(theta)]);n=np.array([np.cos(theta),0,-np.sin(theta)]);p=np.array([x,float(ground(x,z)),z]);tl=p-t*w/2+[0,h,0];tr=p+t*w/2+[0,h,0];return {'TL':tl,'TR':tr,'BL':tl-[0,h,0],'BR':tr-[0,h,0],'backL':tl+n*dep,'backR':tr+n*dep,'mount':p+[0,h,0]+n*mountDepth+t*mountAlong}
 oo=obs[tag];P1,P2=tri(oo['TL']),tri(oo['TR']);ctr=(P1+P2)/2;d=P2-P1;th=np.arctan2(d[0],d[2]);w=np.linalg.norm(d[[0,2]]);x,z=ctr[[0,2]];h=ctr[1]-ground(x,z)
 def residual(q,exclude=None):
  P=coords(q);res=[]
  for k,rows in oo.items():
   for o in rows:
    if o[0]==exclude:continue
    res.extend(project(P[k],o[0])-o[1:])
  res.extend([(q[5]-.43)*3,(q[6]-q[5]/2)*7,q[7]*3,(q[3]-1.5)*2,(q[4]-1.1)*2])
  return np.array(res)
 p0=[x,z,th,np.clip(w,1.01,1.99),np.clip(h,.66,1.39),.43,.215,0]
 lo=[x-1,z-1,th-.55,1,.65,.15,.02,-.4];hi=[x+1,z+1,th+.55,2,1.4,1,.95,.4]
 q=least_squares(residual,p0,bounds=(lo,hi),loss='soft_l1',f_scale=6,max_nfev=500).x
 P=coords(q);er={k:[float(np.linalg.norm(project(P[k],o[0])-o[1:])) for o in rows] for k,rows in oo.items()}
 ids=sorted(set(o[0] for rows in oo.values() for o in rows));loo={}
 for i in ids:
  Q=coords(least_squares(lambda q:residual(q,i),q,bounds=(lo,hi),loss='soft_l1',f_scale=6,max_nfev=300).x);loo[str(i)]=[float(np.linalg.norm(project(Q[k],o[0])-o[1:])) for k,rr in oo.items() for o in rr if o[0]==i]
 old=np.array(min(oldLamps,key=lambda l:abs(l['centerWorldM'][2]-shadeAnchor[tag]))['centerWorldM']);mount=P['mount'];ooS=shade[tag]
 def sr(v):
  T=np.array([mount[0]+v[0],v[1],mount[2]+v[2]]);return np.r_[np.concatenate([project(T,o[0])-o[1:] for o in ooS]),v[[0,2]]*28,(v[1]-old[1])*6]
 v=least_squares(sr,[0,old[1],0],bounds=([-.13,1.4,-.13],[.13,3.4,.13]),loss='soft_l1',f_scale=7).x;sp=[float(mount[0]+v[0]),float(v[1]),float(mount[2]+v[2])]
 err=lambda X:[float(np.linalg.norm(project(X,o[0])-o[1:])) for o in ooS]
 model={'id':'extended-'+tag,'shadeAnchorZ':float(old[2]),'frontCenterXZ':q[:2].tolist(),'tangentAngleRad':float(q[2]),'widthM':float(q[3]),'heightM':float(q[4]),'depthM':float(q[5]),'mountWorldM':mount.tolist(),'shadeWorldM':sp,'frontCorners':{k:v.tolist() for k,v in P.items()},'fitReprojectionPixels':er,'medianFitPixels':float(np.median([v for e in er.values() for v in e])),'leaveOneViewOutPixels':loo,'shadeFit':{'trainingViewCount':len(ooS),'oldErrorsPixels':err(old),'correctedErrorsPixels':err(sp)},'limits':'Front shape constrained to local ground plane; hidden lower and rear corners inferred, shade near vertical fitted to visible centers.'}
 print(tag,model['frontCenterXZ'],model['widthM'],model['heightM'],model['medianFitPixels'],model['shadeFit'],flush=True);models.append(model)
 # Visual overlay only genuine observed photos.
 grid=Image.new('RGB',(len(ids)*500,325),'#222');pal=['#00ffff','#ffff00']
 for j,i in enumerate(ids):
  im=Image.open(root/f'rail-{i}.jpg');dd=ImageDraw.Draw(im);dd.line([tuple(project(P[k],i)) for k in ['TL','TR','BR','BL','TL']],fill=pal[0],width=3);dd.line([tuple(project(P[k],i)) for k in ['TL','backL','backR','TR']],fill='#66aaff',width=3)
  uv=project(sp,i);um=project(mount,i);dd.line((tuple(uv),tuple(um)),fill='#00ff66',width=3)
  for k,rr in oo.items():
   for o in rr:
    if o[0]==i:u,v=o[1:];dd.ellipse((u-4,v-4,u+4,v+4),outline=pal[1],width=2)
  im.thumbnail((500,304));grid.paste(im,(j*500,0));ImageDraw.Draw(grid).text((j*500,304),f'{tag} train z {V[i]["zM"]:.1f}',fill='white')
 grid.save(out/f'{tag}-fit.jpg',quality=94)
(out/'report.json').write_text(json.dumps({'piers':models,'limits':'Three new pier/mount fits from training-only actual perspective labels; bin occludes front of A/B, rear approximate. A shade only one visible training center plus prior height, B/C two. Need independent whole-photo check before selection.'},indent=2))

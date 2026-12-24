"""Fit actual pier faces and vertical lamp mounts in three new visible
southern training-photo windows. Occluded corners are deliberately absent.
Known common stone shape, but front geometry and mounts are fitted anew."""
import json, numpy as np, cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
from learn_native_rail_evidence_339 import ground
cv2.setNumThreads(1)
out=Path('extended-piers-351');out.mkdir(exist_ok=True)
# Two bins obstruct lower front-right: only label visible front/cap geometry.
obs={
'D':{'TL':[(0,1101,405),(1,873,478),(2,410,612)],'TR':[(0,1196,389),(1,997,433),(2,636,556)],'BL':[(0,1075,492),(1,842,574),(2,438,722)],'BR':[(0,1176,463),(1,980,527),(2,635,655)],'mount':[(0,1134,381),(1,916,440),(2,518,552)],'backL':[(0,1066,389),(1,828,449),(2,404,568)]},
'E':{'TL':[(0,1025,313),(1,885,339),(2,636,345)],'TR':[(0,1106,297),(1,961,324)],'BL':[(2,634,415)],'mount':[(0,1054,295),(1,908,318),(2,679,327)],'backL':[(0,1004,306),(1,850,325),(2,617,332)]},
'F':{'TL':[(0,1060,287),(1,950,331),(2,757,405)],'TR':[(0,1116,274),(1,1024,320),(2,871,381)],'BL':[(0,1040,349),(1,936,401),(2,748,490)],'BR':[(0,1100,331),(1,1005,379),(2,855,460)],'mount':[(0,1079,275),(1,977,313),(2,805,380)],'backL':[(0,1038,278),(1,927,320),(2,735,387)]}}
shade={'D':[(1,1040,60)],'E':[(0,1140,76),(1,976,66),(2,690,66)],'F':[(0,1159,74),(1,1047,73),(2,853,65)]}
shadeAnchor={'D':225.3,'E':244.99,'F':264.03}
oldLamps=[]
for file in ('mapillary-far-south-lamps','mapillary-next-south-lamps','mapillary-490-south-lamps'):
 oldLamps+=json.load(open('bund-progress/data/reconstruction/'+file+'.json'))['fixtures']
models=[]
for tag in 'DEF':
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
(out/'report.json').write_text(json.dumps({'piers':models,'limits':'Three new pier/mount fits from training-only actual perspective labels; visitors occlude parts of E, rear approximate. D shade only one visible training center plus prior height, E/F three. Need independent whole-photo check before selection.'},indent=2))

"""Actual whole-photo geometry-reserve projection of measured canopy
voxel support only, not a shaded or physical scene render. No heldout
appearance source entered fit or voxel selection. Fixed source semantic
vegetation and sky masks evaluate silhouette support."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-canopy-1410');r=p/'holdout-1415';o=p/'projection-1416';o.mkdir(exist_ok=True);V=np.load(p/'route-corroborated-canopy-1410-private.npz')['positions'];Q=json.load(open(r/'cases-private.json'));rows=[];proof=Image.new('RGB',(1536,410*len(Q)),'#222');g=ImageDraw.Draw(proof);cv2.setNumThreads(1)
for i,q in enumerate(Q):
 assert q['role']=='holdout';C=np.asarray(q['cameraWorldM']);R=np.asarray(q['rotationWorldToCamera']);W,H=q['resolution'];fx,fy,cx,cy=q['intrinsics'];A=(V-C)@R.T;z=A[:,2];u=fx*A[:,0]/np.maximum(z,.01)+cx;v=fy*A[:,1]/np.maximum(z,.01)+cy;dist=np.linalg.norm(A,axis=1);ok=(z>3)&(dist<75)&(u>=0)&(u<W)&(v>=0)&(v<H);M=np.zeros((H,W),'u1')
 for x,y,zz in zip(u[ok],v[ok],z[ok]):
  radius=int(np.clip(.22*fx/zz,1,20));cv2.circle(M,(int(x),int(y)),radius,255,-1)
 m=M>0;veg=np.asarray(Image.open(r/(q['case']+'-veg-mask.png')))>0;sky=np.asarray(Image.open(r/(q['case']+'-sky-mask.png')))>0
 row={'case':q['case'],'visibleMeasuredVoxelCenters':int(ok.sum()),'projectedSupportPixels':int(m.sum()),'fixedSourceVegetationPixels':int(veg.sum()),'projectedInsideVegetationFraction':float((m&veg).sum()/max(1,m.sum())),'projectedSkyIntrusionFraction':float((m&sky).sum()/max(1,m.sum())),'sourceVegetationCoveredFraction':float((m&veg).sum()/max(1,veg.sum()))};rows.append(row);print(row,flush=True)
 I=np.asarray(Image.open(r/(q['case']+'-ref-private.png')).convert('RGB'));over=I.copy();over[m]=np.uint8(.6*I[m]+.4*np.array([60,230,110]));diag=np.zeros_like(I);diag[m]=[60,230,110];diag[m&sky]=[255,85,50]
 for j,(v0,lab) in enumerate(zip([I,over,diag],['actual independent source','measured voxel support overlay','geometry only | red is sky intrusion'])):
  im=Image.fromarray(v0);im.thumbnail((512,384));proof.paste(im,(j*512,i*410));g.text((j*512+4,i*410+387),q['case']+' '+lab,fill='white')
proof.save(o/'whole-reserve-canopy-1416-private.jpg',quality=94);(o/'projection-1416-public.json').write_text(json.dumps({'rows':rows,'limits':'Geometry diagnostic only; 0.22m image radius projection of measured voxel centers. No scene visibility/occlusion test and no actual rendered foliage appearance. Source camera geometry fixed; no appearance reserve colors used for fit.'},indent=2))

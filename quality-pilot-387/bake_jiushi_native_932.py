"""Two fixed metric façade planes, real original panorama pixels, with
manually bounded source-only visible regions. Match colors by multi-view
agreement; no source-color fill outside visible support."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'hsbc-south-flank-903'
F=json.load(open(d/'jiushi-plane-930-public.json'));S=json.load(open(d/'jiushi-side-plane-931-public.json'));R=json.load(open(d/'jiushi-axes-929-public.json'));FC=np.array(F['frontPlaneCenterXZ']);FN=np.array(F['eastNormalXZ']);FT=np.array(F['alongAxisXZ']);SC=np.array(S['sidePlaneCenterXZ']);SN=np.array(S['southNormalXZ']);ST=np.array(S['alongAxisXZ'])
corner=np.linalg.solve(np.array([FN,SN]),np.array([FC@FN,SC@SN]));roof=np.array(R['roofCornerWorldM']);left=np.array(R['wallEdgeTracks']['leftShoulder']['worldM']);right=np.array(R['wallEdgeTracks']['rightWallUpper']['worldM'])
length=float((right[[0,2]]-corner)@FT);depth=float((corner-left[[0,2]])@ST)
print('corner',corner,'length',length,'depth',depth,flush=True)
assert 45<length<75 and 15<depth<40
P={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
front={244:[(480,192),(610,198),(588,232),(540,262),(480,284)],256:[(380,188),(616,207),(580,250),(514,275),(380,303)],268:[(302,187),(593,220),(578,254),(507,276),(384,318),(302,330)],280:[(242,183),(537,221),(535,257),(435,291),(340,329),(242,340)],292:[(177,183),(466,221),(466,292),(380,312),(251,346),(177,350)]}
side={244:[(421,226),(473,194),(475,302),(421,324)],256:[(325,221),(377,191),(376,351),(325,379)],268:[(242,216),(295,189),(296,367),(242,383)],280:[(185,210),(238,183),(238,350),(185,372)],292:[(119,207),(173,181),(173,343),(119,367)]}
report={'frontCornerXZ':corner.tolist(),'frontLengthM':length,'sideDepthM':depth,'frontAxisXZ':FT.tolist(),'sideAxisXZ':(-ST).tolist(),'roofCornerWorldM':roof.tolist(),'bottomMassY':15.1,'mainRoofY':float(np.mean([left[1],right[1]])+2.5),'assumedWallHeightRangeM':[42.,76.],'planes':{},'limits':'Two independently calibrated visible planes; height and visible edge positions derived from real training photographs. Main roof cap and rear mass inferred, not measured closed mesh. 305 held out from color baking; original whole-photo holdouts excluded.'}
for name,axis,L,polys in [('front',FT,length,front),('side',-ST,depth,side)]:
 W=int(np.ceil(L*32));H=1088;bottom,top=42.,76.;u,v=np.meshgrid(np.linspace(0,L,W),np.linspace(top,bottom,H));xz=corner+u[...,None]*axis;X=np.stack([xz[...,0],v,xz[...,1]],-1)
 rgb=[];ok=[]
 for k,poly in polys.items():
  q=P[k];z=poses[q['sourceId']];rv=X-np.array(q['cameraWorldM']);cc=rv@np.array(q['rotationWorldToCamera']).T;px=cc[...,:2]/np.maximum(cc[...,2:],.01)*q['focalPx']+np.array(q['imageSize'])/2
  mask=np.zeros((q['imageSize'][1],q['imageSize'][0]),'u1');cv2.fillPoly(mask,[np.asarray(poly,'i4')],255);mask=cv2.erode(mask,np.ones((7,7),'u1'));valid=cv2.remap(mask,px[...,0].astype('f4'),px[...,1].astype('f4'),cv2.INTER_NEAREST)>0
  ray=X-np.array(z['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);r=ray@np.array(z['rotationCameraToWorld']);lon=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);lat=.5-np.arcsin(np.clip(r[...,1]/dist,-1,1))/np.pi
  im=np.asarray(Image.open(Path('native-route-train')/(q['sourceId']+'.jpg')).convert('RGB'));h,w=im.shape[:2];col=cv2.remap(im,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);rgb.append(col);ok.append(valid)
 A=np.stack(rgb).astype('f4');V=np.stack(ok);n=V.sum(0);score=np.zeros(V.shape,'f4')
 for i in range(len(polys)):
  for j in range(len(polys)):
   if i!=j:score[i]+=np.minimum(np.abs(A[i]-A[j]).mean(-1),65)*V[j]
  score[i]/=np.maximum(n-1,1);score[i]+=i*.4;score[i,~V[i]]=1e6
 out=np.take_along_axis(A,score.argmin(0)[None,...,None],axis=0)[0].astype('u1');valid=n>=2;out[~valid]=0
 Image.fromarray(np.dstack([out,valid.astype('u1')*255])).save(d/f'jiushi-{name}-932-rgba.png');report['planes'][name]={'extentAlongHeightM':[0,L,bottom,top],'corroboratedPixels':int(valid.sum()),'corroboratedCoverage':float(valid.mean()),'sourceKeys':list(polys)}
(d/'jiushi-atlases-932-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

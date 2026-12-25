"""Two accepted independently matched window anchors define a vertical
facade plane. Approximate upper and lower edges from front-source visible
cornice quads; native panorama texture sampled directly from fixed plane.
Use only actual training photos, reject foreground vegetation/people and
out-of-mask rays. No named identity or geometry selection yet."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
p=Path('quality-pilot-387/south-plaza-structure-856');d=Path('quality-pilot-387/south-red-facade-864');r=json.load(open(d/'manual-865-public.json'));M={q['key']:q for q in json.load(open(p/'manifest-private.json'))['sources']};poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
assert r['tracks']['leftLowerBrightWindow']['accepted'] and r['tracks']['rightLowerBrightWindow']['accepted']
C0=np.array(r['lowerWindowPlaneCenterXZ']);n=np.array(r['eastNormalXZ']);t=np.array(r['alongAxisXZ'])
# Visible front masonry corners; lower exact wall/floor obscured and omitted.
poly={'view-175':[(586,315),(738,314),(738,374),(586,379)],'view-183':[(512,309),(680,303),(680,366),(512,371)],'view-191':[(397,296),(563,294),(563,361),(397,367)],'view-199':[(239,293),(432,290),(432,356),(239,353)]}
def plane_uv(k,uv):
 q=M[k];V=np.asarray(q['rotationWorldToCamera']).T@np.r_[(np.array(uv)-np.array(q['imageSize'])/2)/q['focalPx'],1];C=np.array(q['cameraWorldM']);scale=(C0-C[[0,2]])@n/(V[[0,2]]@n);X=C+V*scale;return [(X[[0,2]]-C0)@t,X[1]]
ext=[]
for k,pts in poly.items():
 q=np.array([plane_uv(k,xy) for xy in pts]);ext.append([float(q[:,0].min()),float(q[:,0].max()),float(q[:,1].min()),float(q[:,1].max())])
bounds=np.median(ext,axis=0);lo,hi,y0,y1=bounds;W,H=1024,480;u,v=np.meshgrid(np.linspace(lo,hi,W),np.linspace(y1,y0,H));XZ=C0+u[...,None]*t;P=np.stack([XZ[...,0],v,XZ[...,1]],-1)
print('866 candidate bounds',bounds,ext,flush=True)
samples=[]
for k,pts in poly.items():
 q=M[k];pose=poses[q['sourceId']];C=np.array(pose['cameraLocalM']);ray=P-C;dist=np.linalg.norm(ray,axis=-1);loc=ray@np.array(pose['rotationCameraToWorld']);lon=np.mod(np.arctan2(loc[...,0],-loc[...,2])/(2*np.pi),1.);lat=.5-np.arcsin(np.clip(loc[...,1]/dist,-1,1))/np.pi
 # Source crop polygon gate + native source semantic building visibility.
 z=ray@np.array(q['rotationWorldToCamera']).T;project=z[...,:2]/np.maximum(z[...,2:3],.01)*q['focalPx']+np.array(q['imageSize'])/2;w,h=q['imageSize'];mask=np.zeros((h,w),'u1');cv2.fillConvexPoly(mask,np.array(pts,'i4'),1);ij=np.clip(project.astype(int),[0,0],[w-1,h-1]);valid=mask[ij[...,1],ij[...,0]]>0
 L=np.asarray(Image.open(Path('capture/train')/(q['sourceId']+'-labels.png')));sem=L[np.clip((lat*L.shape[0]).astype(int),0,L.shape[0]-1),(lon*L.shape[1]).astype(int)%L.shape[1]];valid&=np.isin(sem,[2,6,7])
 im=np.asarray(Image.open(Path('native-route-train')/(q['sourceId']+'.jpg')).convert('RGB'));hh,ww=im.shape[:2];rgb=cv2.remap(im,(lon*ww-.5).astype('f4'),(lat*hh-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);valid=cv2.erode(valid.astype('u1'),np.ones((3,3),'u1'))>0;view=np.mean((ray[...,[0,2]]@(-n))/np.linalg.norm(ray[...,[0,2]],axis=-1))
 samples.append((k,rgb,valid,float(view),int(valid.sum())))
# Highest front-facing actual image selected per patch, no blending that
# causes ghosted windows. Cross-view support separately accounted for.
samples.sort(key=lambda a:(a[4]*a[3]),reverse=True);rgb=np.zeros((H,W,3),'u1');mask=np.zeros((H,W),bool);num=np.zeros((H,W),'u1')
for k,col,valid,view,count in samples:
 use=valid&~mask;rgb[use]=col[use];mask|=valid;num+=valid
rgba=np.dstack([rgb,np.uint8(mask)*255]);Image.fromarray(rgba).save(d/'front-native-dusk-866-rgba.png')
rep={'centerXZ':C0.tolist(),'eastNormalXZ':n.tolist(),'alongAxisXZ':t.tolist(),'boundsAlongHeightM':bounds.tolist(),'sourceEdgeBoundsPerView':ext,'resolution':[W,H],'sourceCoverage':float(mask.mean()),'multipleSourcePixels':int((num>=2).sum()),'sources':[{'key':k,'validPixels':cnt,'frontCosine':a} for k,col,m,a,cnt in samples],'limits':'Plane supported by two accepted manual window axes; edges approximate source rectangle intersections, native dusk appearances include captured illumination. Source semantic mask excludes non-building; no holdout used; existing map/actual rendered check required.'};(d/'atlas-866-public.json').write_text(json.dumps(rep,indent=2));print(rep)

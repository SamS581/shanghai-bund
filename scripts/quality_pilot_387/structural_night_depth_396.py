"""Stable, facade-scale photographic depth from mapped footprints and manually
segmented individual building regions of one licensed public image. Source
silhouette and colors unchanged. This is an estimated front-surface model,
not a surveyed or fully textured volume."""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt,gaussian_filter
cv2.setNumThreads(2)
root=Path('quality-pilot-387');out=root/'native-night-396';out.mkdir(exist_ok=True);cal=json.load(open(root/'assets/night/physical-calibration-396.json'));s=next(q for q in cal['sources'] if q['sourceIndex']==0);osm=json.load(open('bund-repo/data/bund-osm.json'));manifest=json.load(open('release382/Full-scene/scene-manifest.json'));img=np.asarray(Image.open(out/'night-color.png').convert('RGBA'))
C=np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);G,H=768,512;F0=s['focalPxAt1200'];fx=F0/1200*G;fy=F0/800*H;px=s['principalAt1200'][0]/1200*G;py=s['principalAt1200'][1]/800*H
y,x=np.mgrid[:H,:G].astype('f4');rays=np.stack([(x+.5-px)/fx,(y+.5-py)/fy,np.ones_like(x)],-1)@R
alpha=cv2.resize(img[...,3],(G,H),interpolation=cv2.INTER_AREA)>0;active=cv2.dilate(alpha.astype('u1'),np.ones((5,5),'u1'))>0;iy,ix=np.where(active);ray=rays[iy,ix];rz=ray[:,[0,2]];D=np.full(len(ray),np.inf,'f4');ID=np.full(len(ray),-1,'i4')
# Explicit vertical-face ray intersection in geographic coordinates. Heights
# from existing mapped context (some estimates), not new measured depths.
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
for j,b in enumerate(osm['east']):
 ring=np.array(b['ring'],'f4');h=float(b.get('height') or 18)
 if h<1:continue
 for A,B in zip(ring,np.roll(ring,-1,axis=0)):
  E=B-A;delta=A-C[[0,2]];den=cross(rz,E);valid=abs(den)>1e-8;t=np.divide(cross(delta,E),den,out=np.full(len(den),-1.,'f8'),where=valid);u=np.divide(cross(delta,rz),den,out=np.full(len(den),-1.,'f8'),where=valid);ey=C[1]+ray[:,1]*t
  ok=(t>150)&(t<D)&(u>=0)&(u<=1)&(ey>=-5.55)&(ey<=h);D[ok]=t[ok];ID[ok]=j
mapD=np.zeros((H,G),'f4');ok=np.isfinite(D);mapD[iy[ok],ix[ok]]=D[ok];support=mapD>150
# Fallback previous world depth for portions absent in the map.
old=np.load(root/'skyline-anchor/skyline-stitched-mesh.npz');pc=(old['positions']-C)@R.T;col=np.rint(pc[:,0]/np.maximum(pc[:,2],.1)*fx+px-.5).astype(int);row=np.rint(pc[:,1]/np.maximum(pc[:,2],.1)*fy+py-.5).astype(int);ok=(pc[:,2]>150)&(row>=0)&(row<H)&(col>=0)&(col<G);oldDepth=np.zeros((H,G),'f4');oldDepth[row[ok],col[ok]]=pc[ok,2]
dist,idx=distance_transform_edt(~(oldDepth>150),return_indices=True);prior=oldDepth[tuple(idx)]
# Building grouping in original 1200x800 public source image. Most are vertical
# front surfaces. The four tall landmarks separately use triangulated axes.
# Each segment takes robust median geometric forward depth and remains coherent.
groups=[(0,150),(150,200),(200,263),(263,314),(314,392),(392,450),(450,500),(500,550),(550,622),(622,680),(680,739),(739,775),(775,821),(821,883),(883,936),(936,990),(990,1100),(1100,1200)]
colDepth=[];groupReport=[]
for l,h in groups:
 region=(x>=l/1200*G)&(x<h/1200*G)&alpha;v=mapD[region&support]
 if len(v)>20:depth=float(np.median(v));source='mapped face intersections'
 else:depth=float(np.median(prior[region])) if region.any() else 850.;source='inherited depth'
 colDepth.append(((l+h)/2/1200*G,depth));groupReport.append({'x1200':[l,h],'forwardDepthM':depth,'source':source,'mappedSupport':len(v)})
# Use smoothed depths by column for continuous shore context; avoid high
# frequency variations that tear individual buildings. Depth grid remains 3D.
allx=np.arange(G);smooth=np.interp(allx,[q[0] for q in colDepth],[q[1] for q in colDepth]);smooth=gaussian_filter(smooth,3.5);dep=np.broadcast_to(smooth[None,:],(H,G)).copy().astype('f4')
# Map actual dominant facade separately in visible upper landmarks.
pearl=manifest['pearlLandmark']['axisXZ'];axes=manifest['upperLandmarks']['axes']
def camera_depth(axis,height,offset):return float((np.array([axis[0],height,axis[1]])-C)@R[2]-offset)
regions=[
 ('Pearl upper structure',[(397,150),(454,150),(455,525),(394,525)],camera_depth(pearl,210,18)),
 ('Shanghai Tower upper',[(768,252),(818,252),(825,449),(768,449)],camera_depth(axes[0]['axisXZ'],470,35)),
 ('SWFC upper',[(680,340),(726,340),(726,388),(680,388)],camera_depth(axes[1]['axisXZ'],370,25)),
 ('Jin Mao upper',[(681,378),(740,378),(740,491),(681,491)],camera_depth(axes[2]['axisXZ'],360,20))]

regionReport=[]
for name,poly,d0 in regions:
 mask=np.zeros((H,G),'u1');cv2.fillPoly(mask,[np.rint(np.asarray(poly)*[G/1200,H/800]).astype('i4')],255);mask=mask>0
 # Vary forward depth gently with elevation using actual ray x/y projection
 # to a vertical plane, not a single constant camera-distance plane.
 # Use forward-depth at the representative tower midpoint; approximate face
 # plane perpendicular to horizontal direction from the public camera.
 v=C[[0,2]];centerY=float(np.median(y[mask]));refdir=np.mean(rays[mask][:,[0,2]],axis=0);refdir/=np.linalg.norm(refdir);norm=np.einsum('ijk,k->ij',rays[...,[0,2]],refdir);ref=float(np.median(norm[mask]));planeD=d0*ref/np.maximum(norm,.20)
 dist=distance_transform_edt(mask);weight=np.clip(dist/3.,0,1);dep=dep*(1-weight)+planeD*weight
 regionReport.append({'name':name,'planeForwardDepthM':d0,'pixels':int((mask&alpha).sum())})
dep=np.where(active,dep,0);P=C+rays*dep[...,None];ids=np.arange(G*H).reshape(H,G);faces=np.concatenate([np.stack([ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]],-1).reshape(-1,3),np.stack([ids[:-1,1:],ids[1:,:-1],ids[1:,1:]],-1).reshape(-1,3)]);ds=dep.ravel()[faces];faces=faces[ds.min(1)>150];used=np.unique(faces);lut=np.full(G*H,-1,'i4');lut[used]=np.arange(len(used));uv=np.stack([(x+.5)/G,1-(y+.5)/H],-1).reshape(-1,2)[used]
np.savez_compressed(out/'night-mesh.npz',positions=P.reshape(-1,3)[used].astype('f4'),triangles=lut[faces].astype('i4'),uv=uv.astype('f4'));Image.fromarray(np.uint8(np.clip((dep-500)/1400*255,0,255))).save(out/'structural-depth.png')
rep={'source':'OpenStreetMap ODbL 1.0 mapped building rings/heights; public Ernest Jourdier CC BY4.0 source photo; actual tower axes from prior public training imagery','mapBuildings':len(osm['east']),'mapSupportedPhotoCells':int((support&alpha).sum()),'eligiblePhotoCells':int(alpha.sum()),'segments':groupReport,'towerRegions':regionReport,'triangles':len(faces),'limits':'Estimated coherent depth surfaces based on mapped real footprints and approximate heights/major tower calibration. Color and alpha unchanged. Not a fully modeled backside or exact survey.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

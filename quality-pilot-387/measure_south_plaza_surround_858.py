"""Inspect actual cross-supported depth near the documented illuminated
plaza installation. Filter source views by hand-defined image-space
silhouette and exclude vegetation/people/vehicles; measure lower surround
radial envelope with independently supported voxel centers. Dynamic light
colors provide unreliable stereo, report coverage honestly."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
p=Path('quality-pilot-387/south-plaza-structure-856');b=json.load(open(p/'bowl-857-public.json'));X0=np.array(b['topRingCenterWorldM']);M={q['key']:q for q in json.load(open(p/'manifest-private.json'))['sources']};poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
# Conservative overall visible bounds from actual full-resolution training
# crop, excluding foreground hedge, road, and sky. Vegetation masks remove
# cross-occlusions. Intentionally do not use the withheld evaluation source.
polys={
'view-175':[(482,446),(512,405),(555,389),(625,386),(691,390),(716,410),(716,452),(792,456),(797,493),(720,491),(626,470),(518,461)],
'view-183':[(451,460),(482,413),(527,389),(593,379),(669,380),(726,396),(729,442),(781,433),(848,447),(858,475),(839,508),(746,502),(615,484),(525,473)],
'view-191':[(421,456),(451,405),(505,380),(581,373),(659,374),(703,393),(745,427),(831,432),(880,469),(865,502),(760,499),(666,487),(500,489),(433,479)],
'view-199':[(411,450),(456,398),(506,377),(594,373),(682,388),(723,415),(795,432),(838,451),(831,482),(712,488),(530,489),(424,489)],
'view-207':[(405,445),(470,402),(538,382),(623,380),(680,401),(734,435),(791,452),(781,472),(695,480),(528,482),(414,498)],
'view-215':[(408,451),(447,394),(526,384),(603,383),(652,404),(714,447),(758,451),(745,466),(639,478),(490,488)],
'view-223':[(411,447),(450,400),(510,391),(575,392),(614,406),(651,438),(690,453),(648,461),(557,466),(447,482)],
'view-231':[(455,445),(472,399),(513,393),(575,398),(613,405),(648,435),(643,449),(584,464),(460,485)]
}
P=[];cams=[];color=[];per=[]
for i,(key,poly) in enumerate(polys.items()):
 q=M[key];cam=poses[q['sourceId']];C=np.array(cam['cameraLocalM']);R=np.array(q['rotationWorldToCamera']);z=np.load(Path('capture/depth')/(q['sourceId']+'.npz'));h,w=z['shape'];v,u=np.divmod(z['index'],w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=(ray@np.asarray(cam['rotationCameraToWorld']).T)*z['depth'][:,None]+C
 V=(X-C)@R.T;uv=V[:,:2]/np.maximum(V[:,2:],.1)*q['focalPx'] + np.array(q['imageSize'])/2
 mask=np.zeros(tuple(q['imageSize'][::-1]),'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],1);W,H=q['imageSize'];k=(V[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
 ij=np.clip(uv.astype(int),[0,0],[W-1,H-1]);k&=mask[ij[:,1],ij[:,0]]>0
 sem=np.asarray(Image.open(Path('capture/train')/(q['sourceId']+'-labels.png')));sem=sem[np.clip(((v+.5)/h*sem.shape[0]).astype(int),0,sem.shape[0]-1),np.clip(((u+.5)/w*sem.shape[1]).astype(int),0,sem.shape[1]-1)]
 rad=np.linalg.norm(X[:,[0,2]]-X0[[0,2]],axis=1)
 # Source capture structure is below the upper promenade; control range
 # includes rim, curved wall and base, excludes remote buildings.
 k&=(rad<12)&(X[:,1]>-6)&(X[:,1]<2.5)&(z['agree']>=1)&~np.isin(sem,[8,10,11,12,13])
 rgb=np.asarray(Image.open(p/(key+'.jpg')).convert('RGB'));P.append(X[k]);cams.append(np.full(k.sum(),i,np.int32));color.append(rgb[ij[k,1],ij[k,0]]);per.append({'source':key,'points':int(k.sum())})
P=np.concatenate(P);cams=np.concatenate(cams);color=np.concatenate(color);pitch=.28
if len(P):
 vox=np.unique(np.floor(P/pitch).astype('i4'),axis=0);V=(vox+.5)*pitch;T=cKDTree(P);nbr=T.query_ball_point(V,.50);support=np.array([len(np.unique(cams[j])) for j in nbr]);counts=np.array([len(j) for j in nbr]);ok=support>=2;V=V[ok];support=support[ok]
 # Profile bins radial angle on observed plausible surround outside gold bowl.
 delta=V[:,[0,2]]-X0[[0,2]];rad=np.linalg.norm(delta,axis=1);ang=np.mod(np.arctan2(delta[:,1],delta[:,0]),2*np.pi);rings=[]
 for k in range(12):
  ix=(ang>=k*np.pi/6)&(ang<(k+1)*np.pi/6)&(rad>b['topRadiusM']+.25)
  if ix.sum()<4:continue
  rings.append({'angleCenterDeg':(k+.5)*30,'voxels':int(ix.sum()),'radiusMedianM':float(np.median(rad[ix])),'radiusP90M':float(np.percentile(rad[ix],90)),'topY90M':float(np.percentile(V[ix,1],90)),'groundY10M':float(np.percentile(V[ix,1],10))})
else:V=np.zeros((0,3));support=np.zeros(0);rings=[]
np.savez_compressed(p/'surround-858-depth-private.npz',raw=P,rawColor=color,rawCameras=cams,positions=V,support=support)
rep={'trainingViews':per,'actualDepthPoints':len(P),'corroboratedVoxelCenters':len(V),'medianSupport':float(np.median(support)) if len(support) else None,'observedSurroundAngularBins':rings,'limits':'Selected static source rays may include adjacent plaza and railing; sparse multiview depth on moving illuminated surfaces is uncertain. Radial profile evidence only, actual surround must be validated, no exact topology claim.'};(p/'surround-858-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
# Orthographic top-down evidence grid, not a rendered scene.
out=Image.new('RGB',(800,820),(25,25,25));dr=ImageDraw.Draw(out);scale=28;cx,cz=X0[[0,2]]
for i,q in enumerate(V):
 x=400+(q[0]-cx)*scale;y=400+(q[2]-cz)*scale;h=int(np.clip((q[1]+6)/9,0,1)*255);dr.ellipse((x-2,y-2,x+2,y+2),fill=(h,220-h//2,90))
for rad in [b['topRadiusM'],6,9,12]:
 rr=rad*scale;dr.ellipse((400-rr,400-rr,400+rr,400+rr),outline='#999',width=1);dr.text((400+rr-30,400),f'{rad:.1f}m',fill='white')
dr.text((10,785),'Corroborated source depth voxel centers, viewed top-down; not a render.',fill='white');out.save(p/'surround-858-depth-proof-private.jpg',quality=92)

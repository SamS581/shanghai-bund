"""Fit localized ornamental crown candidates to independently supported
foliage voxels (not absent-point deletion). Define spatial peak seeds on
training-only voxel map; local source-supported bounding heights and
center estimates. Source projection proof before actual holdout tests."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'south-plaza-tree-audit-876';a=np.load(d/'supported-tree-voxels-877-private.npz');V=a['positions'];S=a['support'];M={q['key']:q for q in json.load(open(p/'south-plaza-structure-856/manifest-private.json'))['sources']}
seeds=np.array([[26,156],[29,163],[22,166],[25,172],[31,172],[27,183],[33,195],[34,203],[35,209],[37,215],[41,224],[44,233],[48,242],[52,251],[56,261],[64,280]],float)
D=np.linalg.norm(V[:,None,[0,2]]-seeds[None,:,:],axis=-1);which=D.argmin(1);dist=D.min(1);rows=[]
for i,seed in enumerate(seeds):
 sel=(which==i)&(dist<2.7)&(S>=4)&(V[:,1]>-.2)
 A=V[sel];W=S[sel]
 if len(A)<10:continue
 c=np.average(A[:,[0,2]],axis=0,weights=W);hi=np.percentile(A[:,1],97);width=np.percentile(np.linalg.norm(A[:,[0,2]]-c,axis=1),90)
 if hi<.3:continue
 # Conservative physical crown height: add small unobserved-edge allowance,
 # use an explicit low-plaza ground baseline and keep trunk narrower than crown.
 h=max(3.4,min(6.8,float(hi+3.4+.45)));rad=max(.9,min(2.4,float(width+.24)))
 rows.append({'seed':i,'centerXZ':c.tolist(),'supportedVoxels':int(len(A)),'medianIndependentCameras':float(np.median(W)),'highest97pY':float(hi),'groundEstimateY':-3.4,'modeledHeightM':h,'modeledCrownRadiusM':rad})
def project(q,P):
 v=(np.asarray(P)-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;return v[...,:2]/v[...,2:3]*q['focalPx']+np.array(q['imageSize'])/2
out=Image.new('RGB',(1728,700),'#111111');g=ImageDraw.Draw(out)
for i,z in enumerate([175,183,191,199,207,215,223,231,239]):
 k=f'view-{z}';q=M[k];im=Image.open(p/'south-plaza-structure-856'/f'{k}.jpg').convert('RGB');dd=ImageDraw.Draw(im)
 for row in rows:
  x,z0=row['centerXZ'];y=row['groundEstimateY'];h=row['modeledHeightM'];rad=row['modeledCrownRadiusM'];P=np.array([[x,y,z0],[x,y+h,z0],[x,y+h*.72,z0],[x+rad,y+h*.72,z0],[x-rad,y+h*.72,z0],[x,y+h*.72,z0+rad],[x,y+h*.72,z0-rad]])
  a=project(q,P);c=a[2];r=np.max(np.linalg.norm(a[3:]-c,axis=1))
  if not (0<c[0]<1152 and 0<c[1]<864):continue
  dd.line([tuple(a[0]),tuple(a[1])],fill='magenta',width=2);dd.ellipse((c[0]-r,c[1]-r,c[0]+r,c[1]+r),outline='lime',width=2);dd.text((c[0]+r+3,c[1]),str(row['seed']),fill='white',stroke_width=1,stroke_fill='black')
 im=im.crop((0,330,1152,560)).resize((576,115));x=i%3*576;y=i//3*200;out.paste(im,(x,y+25));g.text((x+5,y+5),f'{z}m train • candidate crown + approximate stem',fill='white')
out.save(d/'source-ornamental-tree-879-proof-private.jpg',quality=95)
rep={'seedCandidates':len(seeds),'supportedCandidates':len(rows),'rows':rows,'limits':'Positions are weighted observed foliage voxel centers, not independently triangulated root locations. Heights derived from supported local cloud plus modest estimated crown margin; lower plaza ground estimated. Candidate source projections and actual heldout comparison required before replacing previous trees.'}
(d/'ornamental-centers-879-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

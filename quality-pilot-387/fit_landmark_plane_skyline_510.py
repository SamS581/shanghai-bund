"""Object-aware frontal photo surfaces for the most prominent observed
Pudong towers. Train-only polygon regions; robust per-region inverse-depth
plane fit from accepted multiview stereo. Keep prior solid context outside
these regions, rather than smear uncertain low/peripheral facades."""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image
cv2.setNumThreads(2)
p=Path('quality-pilot-387');src=p/'skyline-sweep-505';d=p/'skyline-sweep-503';out=p/'skyline-sweep-510';out.mkdir(exist_ok=True)
A=np.array(Image.open(src/'native-color-alpha.png').convert('RGBA'),copy=True);H2,W2=A.shape[:2];H,W=H2//2,W2//2;f=W2/(2*math.tan(math.radians(95)/2));cy=H2*.77;C=np.asarray(json.load(open(src/'report-private.json'))['sourceCameraWorldM'])
D=np.load(d/'depth-private.npz');known=D['valid'];raw=D['depthX'];Y,X=np.mgrid[:H,:W].astype('f4')
# These boundaries were read only from the native training anchor. Avoid
# lower waterfront and uncertain outer context; each region is not a claim
# of exact building semantics or measured rear geometry.
regions=[
 ('Pearl tower',[(337,145),(352,145),(352,225),(362,237),(359,259),(350,267),(352,325),(367,339),(361,350),(319,350),(319,333),(334,327),(335,261),(325,253),(325,235),(337,224)]),
 ('Shanghai Tower upper',[(625,178),(656,178),(657,302),(649,328),(629,328),(628,270)]),
 ('Financial Center upper',[(574,247),(608,241),(611,299),(607,324),(580,324),(579,287)]),
 ('Jin Mao upper',[(568,255),(581,255),(592,296),(581,327),(558,327),(561,290)]),
 ('IFC west upper façade',[(497,274),(526,275),(526,365),(496,365)]),
 ('IFC east upper façade',[(526,274),(554,274),(556,350),(527,359)]),
 ('central gold tower',[(664,291),(703,291),(706,381),(665,381)]),
 ('central green façade',[(612,298),(627,299),(632,365),(611,365)]),
 ('green lower tower',[(552,298),(571,298),(582,363),(552,363)])
]
# First polygon wins at overlap; source alpha remains authentic.
labels=np.zeros((H,W),'u1');fitrows=[];planes={}
for i,(name,pts) in enumerate(regions,1):
 m=np.zeros((H,W),'u1');cv2.fillPoly(m,[np.array(pts,'i4')],1);m=(m>0)&(labels==0)
 good=m&known&np.isfinite(raw);N=int(good.sum())
 if N<30:continue
 z=raw[good]; med=float(np.median(z));mad=float(np.median(np.abs(z-med)))
 if mad>100:continue # ambiguous depth region remains prior solid geometry
 # Direct inverse-depth plane fit with robust residual, bounded slope.
 u=(X[good]-X[good].mean())/100.;v=(Y[good]-Y[good].mean())/100.;B=np.column_stack([np.ones(N),u,v]);t=1/np.maximum(z-C[0],50.);ok=np.abs(z-med)<max(90,3*mad)
 for _ in range(4):
  w=np.linalg.lstsq(B[ok],t[ok],rcond=None)[0];pred=C[0]+1/np.maximum(B@w,1/2000.);e=np.abs(pred-z);ok=e<max(30,np.percentile(e,75))
 x0=float(X[good].mean());y0=float(Y[good].mean());coords=np.column_stack([np.ones(m.sum()),(X[m]-x0)/100.,(Y[m]-y0)/100.]);zpred=C[0]+1/np.maximum(coords@w,1/2000.)
 usePlane=bool(np.ptp(zpred)<130 and np.median(e)<max(mad*1.1,35))
 if not usePlane:w=np.array([1/(med-C[0]),0,0])
 labels[m]=i;planes[i]=(w,x0,y0)
 fitrows.append({'region':name,'supportedPixels':N,'stereoMedianWorldX':med,'stereoMADWorldX':mad,'acceptedPlanarSlope':usePlane,'fitMedianAbsResidualM':float(np.median(e))})
# Actual native image pixels with soft static polygon edges. Outside region
# all old physical material retained. No new pixels.
lh=cv2.resize(labels,(W2,H2),interpolation=cv2.INTER_NEAREST);fg=lh>0
alpha=np.array(A[...,3],copy=True);dist=cv2.distanceTransform(fg.astype('u1'),cv2.DIST_L2,3);weight=np.clip(dist/5,0,1);alpha=np.uint8(alpha*weight);A[...,3]=alpha;Image.fromarray(A).save(out/'native-color-alpha-regional.png')
# Create separate planar surfaces for each region, with no cross-depth triangles.
pieces=[];uvs=[];tris=[];offset=0;step=4
for i,(w,x0,y0) in planes.items():
 m=(lh==i)&(alpha>0)
 if not m.any():continue
 y,x=np.where(m);us=np.arange(max(0,x.min()-step),min(W2-1,x.max()+step)+1,step);vs=np.arange(max(0,y.min()-step),min(H2-1,y.max()+step)+1,step);U,V=np.meshgrid(us,vs);u=(U/2-x0)/100.;v=(V/2-y0)/100.;z=C[0]+1/np.maximum(w[0]+w[1]*u+w[2]*v,1/2000.)
 pos=np.stack([z,C[1]+(cy-(V+.5))/f*(z-C[0]),C[2]+(U+.5-W2/2)/f*(z-C[0])],-1).reshape(-1,3).astype('f4');uv=np.stack([(U+.5)/W2,1-(V+.5)/H2],-1).reshape(-1,2).astype('f4')
 ids=np.arange(U.size).reshape(U.shape);T=np.concatenate([np.stack([ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]],-1).reshape(-1,3),np.stack([ids[1:,:-1],ids[1:,1:],ids[:-1,1:]],-1).reshape(-1,3)])
 active=cv2.dilate(m.astype('u1'),np.ones((9,9),'u1'))[V,U].reshape(-1)>0;T=T[np.any(active[T],axis=1)];pieces.append(pos);uvs.append(uv);tris.append(T+offset);offset+=len(pos)
np.savez_compressed(out/'mesh-continuous-private.npz',positions=np.concatenate(pieces),uv=np.concatenate(uvs),triangles=np.concatenate(tris).astype('i4'))
json.dump({'sourceCameraWorldM':C.tolist(),'nativeTextureSize':[W2,H2]},open(out/'report-private.json','w'));rep={'trainOnly':True,'regions':fitrows,'vertices':offset,'triangles':sum(len(t) for t in tris),'nativePhotoPixels':int((alpha>0).sum()),'limits':'Frontage-only inverse-depth fits from photo training masks; partial tower surfaces, no unseen backs. Existing solid context remains outside overlap. Evaluate actual novel views.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print(rep)

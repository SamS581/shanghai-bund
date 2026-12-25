"""Piecewise upright skyline façade candidates from labeled training segments.
Unlike pixelwise depth fill, independently constrained vertical planes cannot
stretch an individual roof into horizontal streaks. Depth estimation combines
valid stereo and bidirectional flow, robustly rejecting inconsistent rays.
Unobserved side/rear surfaces remain existing solid city geometry."""
import numpy as np,cv2,json,math
from pathlib import Path
from PIL import Image
cv2.setNumThreads(2)
p=Path('quality-pilot-387');src=p/'skyline-sweep-505';out=p/'skyline-upright-518';out.mkdir(exist_ok=True)
A=np.array(Image.open(src/'native-color-alpha.png').convert('RGBA'));H2,W2=A.shape[:2];H,W=H2//2,W2//2;f=W2/(2*math.tan(math.radians(95)/2));cy=H2*.77;C=np.array(json.load(open(src/'report-private.json'))['sourceCameraWorldM']);D=np.load(p/'skyline-sweep-503/depth-private.npz');F=np.load(p/'skyline-flow-517/55-flow-private.npz');Y,X=np.mgrid[:H,:W].astype('f4')
# Hand bounded polygons read from center training photo, ordered near/foreground first.
# These are texture segmentation regions, not a measured semantic survey.
rect=lambda x0,y0,x1,y1:[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
regions=[
 ('Pearl tower silhouette',[(336,150),(350,150),(350,224),(361,234),(360,261),(350,269),(350,326),(365,337),(362,352),(320,352),(320,338),(333,328),(334,269),(325,259),(325,232),(336,224)]),
 ('gold rounded tower',[(664,296),(684,291),(695,298),(699,386),(664,389)]),
 ('gold right narrow',[(698,302),(717,303),(717,388),(699,389)]),
 ('dark green frontage',[(613,303),(628,299),(632,360),(618,371)]),
 ('lower green tower',[(553,310),(566,306),(572,355),(559,365)]),
 ('brick lower center',[(515,355),(539,355),(543,386),(515,386)]),
 ('lower dark cube',rect(378,367,431,392)),
 ('Pearl base arch',rect(312,350,369,392)),
 ('tan low bank',rect(449,358,496,391)),
 ('front gray block',rect(452,323,488,360)),
 ('left rose cylinder',[(379,326),(403,322),(412,329),(411,365),(380,365)]),
 ('left rose east side',[(411,325),(429,326),(440,340),(439,369),(412,365)]),
 ('left narrow gray',rect(446,305,468,323)),
 ('left central glass',[(424,313),(435,306),(445,315),(445,356),(437,356)]),
 ('left reddish frontage',rect(366,331,379,365)),
 ('north short glass',rect(264,348,293,385)),
 ('left waterfront roof',rect(252,365,315,391)),
 ('left pointed tower',[(229,340),(237,329),(240,315),(246,315),(251,328),(256,344),(256,382),(229,382)]),
 ('rim left buildings',rect(181,354,214,386)),
 ('far left dark tower',rect(99,350,122,386)),
 ('left outer low',rect(38,361,92,391)),
 ('left edge glass',rect(0,319,35,388)),
 ('Shanghai Tower',[(631,184),(651,184),(653,310),(661,340),(659,384),(635,384)]),
 ('Financial Center',[(582,250),(600,247),(606,283),(604,321),(588,326),(579,292)]),
 ('Jin Mao',[(565,273),(573,263),(581,277),(586,326),(568,357),(558,334)]),
 ('IFC dark west',[(500,282),(523,283),(527,356),(500,359)]),
 ('IFC light east',[(525,279),(550,278),(553,349),(529,355)]),
 ('central lower right',rect(631,340,664,391)),
 ('right stepped building',[(717,321),(728,321),(728,338),(737,338),(737,386),(717,386)]),
 ('right medium facade',rect(738,332,758,389)),
 ('right medium narrow',rect(758,342,774,389)),
 ('right outer front one',rect(776,350,790,390)),
 ('right outer front two',rect(794,356,811,390)),
 ('right outer front three',rect(812,359,831,391)),
 ('right outer facade group',rect(835,359,867,392)),
 ('far right urban context',rect(873,362,904,393)),
]
labels=np.zeros((H,W),'u1');fits=[];planes={};rg=np.random.default_rng(23)
for i,(name,poly) in enumerate(regions,1):
 mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],1);m=(mask>0)&(labels==0)&D['alpha']
 # Strong flow measured by ≥3 independent pairs; plane sweep supplemental.
 g=m&D['valid'];h=m&F['valid'];xx=np.r_[X[h],X[g&~h]];z=np.r_[F['depthX'][h],D['depthX'][g&~h]];ww=np.r_[np.full(h.sum(),2.),np.ones((g&~h).sum())]
 if len(z)<35 or h.sum()<15:continue
 xc=float(np.mean(X[m]));U=(xx-xc)/100;B=np.column_stack([np.ones(len(U)),U]);d=1/np.maximum(z-C[0],100)
 # deterministic RANSAC robust vertical façade (depth varies horizontally only)
 best=None
 for _ in range(100):
  ix=rg.choice(len(z),2,replace=False)
  if abs(U[ix[0]]-U[ix[1]])<.04:continue
  w=np.linalg.lstsq(B[ix],d[ix],rcond=None)[0];pred=C[0]+1/np.maximum(B@w,1/2300);e=np.abs(pred-z);ok=e<np.maximum(19,.027*z)
  score=float(ww[ok].sum())
  if best is None or score>best[0]:best=(score,ok,w)
 if best is None:continue
 _,ok,w=best
 for _ in range(3):
  w=np.linalg.lstsq(B[ok]*np.sqrt(ww[ok,None]),d[ok]*np.sqrt(ww[ok]),rcond=None)[0];pred=C[0]+1/np.maximum(B@w,1/2300);e=np.abs(pred-z);ok=e<np.maximum(19,.027*z)
  if ok.sum()<20:break
 yr,xr=np.where(m);zedge=C[0]+1/np.maximum(w[0]+w[1]*(np.array([xr.min(),xr.max()])-xc)/100,1/2300)
 frac=float(ww[ok].sum()/ww.sum());med=float(np.median(e[ok])) if ok.any() else 999.
 if frac<.55 or med>17 or np.ptp(zedge)>max(65,.13*np.mean(zedge)) or zedge.min()<370 or zedge.max()>2000:continue
 if int(ok[:h.sum()].sum())<15:continue
 labels[m]=i;planes[i]=(w,xc);fits.append({'region':name,'samples':len(z),'flowSamples':int(h.sum()),'weightedInlierFraction':frac,'medianInlierDepthResidualM':med,'edgeDepthM':zedge.tolist()})
lh=cv2.resize(labels,(W2,H2),interpolation=cv2.INTER_NEAREST);fg=lh>0;dist=cv2.distanceTransform(fg.astype('u1'),cv2.DIST_L2,3);A[...,3]=np.uint8(A[...,3]*np.clip(dist/4,0,1));Image.fromarray(A).save(out/'native-color-alpha.png')
# Independent rectangles for each planar tile; no cross-depth faces.
Ps=[];Us=[];Ts=[];off=0;step=4
for i,(w,xc) in planes.items():
 m=(lh==i)&(A[...,3]>0)
 if not m.any():continue
 mask=cv2.dilate(m.astype('u1'),np.ones((7,7),'u1'));y,x=np.where(m);u=np.arange(max(0,x.min()-step),min(W2-1,x.max()+step)+1,step);v=np.arange(max(0,y.min()-step),min(H2-1,y.max()+step)+1,step);U,V=np.meshgrid(u,v);z=C[0]+1/np.maximum(w[0]+w[1]*(U/2-xc)/100,1/2300)
 P=np.stack([z,C[1]+(cy-V-.5)/f*(z-C[0]),C[2]+(U+.5-W2/2)/f*(z-C[0])],-1).reshape(-1,3).astype('f4');uv=np.stack([(U+.5)/W2,1-(V+.5)/H2],-1).reshape(-1,2).astype('f4');ids=np.arange(U.size).reshape(U.shape);T=np.concatenate([np.stack([ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]],-1).reshape(-1,3),np.stack([ids[1:,:-1],ids[1:,1:],ids[:-1,1:]],-1).reshape(-1,3)]);valid=mask[V,U].ravel()>0;T=T[np.any(valid[T],axis=1)];Ps.append(P);Us.append(uv);Ts.append(T+off);off+=len(P)
np.savez_compressed(out/'mesh-private.npz',positions=np.concatenate(Ps),uv=np.concatenate(Us),triangles=np.concatenate(Ts).astype('i4'))
rep={'trainingOnly':True,'sourceCameraWorldM':C.tolist(),'nativeTextureSize':[W2,H2],'regionsAttempted':len(regions),'regionsAccepted':len(fits),'regions':fits,'triangles':sum(len(t) for t in Ts),'nativePhotoPixels':int((A[...,3]>0).sum()),'limits':'Front-facing upright plane per manually bounded source region; only observed native pixels; room-scale plausible parallax not independently verified. Unseen sides remain old solid context.'}
(out/'report-private.json').write_text(json.dumps(rep,indent=2));print(rep)

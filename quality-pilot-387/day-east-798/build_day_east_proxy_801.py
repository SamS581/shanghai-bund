"""First conservative actual daylight source-depth proxy on separately
registered upper buildings. 2025 CC BY4.0 licensed photo; no training
holdout colors. Depth support comes from prior three-anchor stereo fusion.
Individual-region depth fits are bounded approximations, not full city scan.
Exclude lower Pearl/gold tower where reserve registration is poor."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt,gaussian_filter
p=Path(__file__).parent;d=json.load(open(p/'manual-calibration-800-private.json'));C=np.asarray(d['C']);R=np.asarray(d['R']);K=np.asarray(d['K']);W,H=d['size']
a=np.load(p.parent/'skyline-anchor-fusion-512/fused-world-samples-private.npz');X=a['points'];Z=(X-C)@R.T;uv=Z[:,:2]/Z[:,2,None]*K.diagonal()[:2]+K[:2,2]
# Fixed manual photo silhouettes. Treat each as a distinct real object.
# Only tested upper visible areas; conservative edges avoid sky/background.
regions=[
 ('pearl-upper',[(582,18),(586,18),(586,205),(597,218),(597,236),(590,247),(592,309),(606,315),(617,330),(622,348),(619,368),(611,380),(604,386),(604,624),(562,624),(561,384),(551,376),(544,364),(541,346),(545,329),(555,316),(574,309),(574,248),(568,236),(569,219),(580,205)],[],(760,1030)),
 ('shanghai-upper',[(1191,244),(1205,240),(1221,241),(1236,246),(1239,316),(1243,393),(1246,475),(1247,574),(1246,593),(1175,595),(1179,552),(1186,468),(1189,369)],[],(1260,1780)),
 ('swfc-upper',[(1021,406),(1087,400),(1083,490),(1056,491),(1050,456),(1040,450),(1034,474),(1022,488)], [[(1032,422),(1076,421),(1070,446),(1039,447)]], (1350,1900)),
 ('ifc-dark-upper',[(934,490),(946,488),(968,493),(988,498),(998,506),(999,616),(988,618),(978,628),(936,632)],[],(950,1370)),
 ('narrow-crown',[(727,553),(738,549),(762,549),(774,552),(773,588),(772,665),(752,686),(723,720),(722,704),(731,671),(728,610)],[],(1080,1490)),
 ('hsbc-glass-front-upper',[(1054,497),(1109,487),(1121,625),(1122,653),(1052,660),(1053,557)],[],(1150,1660)),
]
img=Image.open(p/'supanut-2025-native.jpg').convert('RGB')
small=np.array(img.resize((W,H),Image.Resampling.LANCZOS));scale=3;Ws,Hs=W*scale,H*scale
texture=np.array(img.resize((Ws,Hs),Image.Resampling.LANCZOS))
alpha=np.zeros((H,W),dtype='f4');depthimg=np.zeros((H,W),dtype='f4');labels=np.zeros((H,W),'u1');verts=[];UV=[];faces=[];rows=[]
for lab,(name,poly,holes,window) in enumerate(regions,1):
 raw=np.zeros((H,W),'u1');cv2.fillPoly(raw,[np.array(poly,'i4')],1)
 for hole in holes:cv2.fillPoly(raw,[np.array(hole,'i4')],0)
 # Limit to small genuinely visible mask. No fill across aperture or object
 # boundaries. GrabCut refinement only on the 3-px contour neighborhood.
 sure=cv2.erode(raw,np.ones((5,5),'u1'))>0;near=cv2.dilate(raw,np.ones((3,3),'u1'))>0
 m=np.zeros_like(raw);m[near]=cv2.GC_PR_BGD;m[raw>0]=cv2.GC_PR_FGD;m[sure]=cv2.GC_FGD
 try:
  bg=np.zeros((1,65),np.float64);fg=bg.copy();cv2.grabCut(small,m,None,bg,fg,2,cv2.GC_INIT_WITH_MASK);mask=np.isin(m,[cv2.GC_FGD,cv2.GC_PR_FGD])&(raw>0)
 except cv2.error:mask=raw>0
 mask &= labels==0
 u=np.rint(uv[:,0]).astype(int);v=np.rint(uv[:,1]).astype(int);inside=(u>=0)&(u<W)&(v>=0)&(v<H)&(Z[:,2]>100)
 sel=inside.copy();sel[inside]&=mask[v[inside],u[inside]]
 sel&=(X[:,0]>window[0])&(X[:,0]<window[1])
 ids=np.flatnonzero(sel)
 if len(ids)<30:
  print(name,'REJECT',len(ids));continue
 # Fit bounded inverse forward-depth plane, robust to stereo edge mistakes.
 pts=uv[ids];zz=Z[ids,2];x0,y0=pts.mean(0);B=np.c_[np.ones(len(ids)),(pts[:,0]-x0)/80,(pts[:,1]-y0)/80];med=np.median(zz);ok=abs(zz-med)<max(45,np.median(abs(zz-med))*3)
 for _ in range(4):
  beta=np.linalg.lstsq(B[ok],1/zz[ok],rcond=None)[0];Dpred=1/(B@beta);err=abs(Dpred-zz);ok=err<max(30,np.quantile(err,.8))
 Y0,X0=np.mgrid[:H,:W].astype('f4');Dpoly=1/(beta[0]+beta[1]*(X0-x0)/80+beta[2]*(Y0-y0)/80)
 # Constrain extrapolation to physically supported depth span within each
 # single object. Curved roofs use median silhouette-facing depth if a
 # fitted plane exceeds the accepted measured regional distribution.
 qlo,qhi=np.percentile(zz[ok],[5,95]);Dp=Dpoly[mask]
 if not np.all(np.isfinite(Dp)) or np.any(Dp<qlo-90) or np.any(Dp>qhi+90) or np.ptp(Dp)>max(120,qhi-qlo+90):
  beta=np.array([1/med,0.,0.]);Dpoly=np.full((H,W),med,'f4')
 else:Dpoly=np.clip(Dpoly,qlo-25,qhi+25)
 # Distance-to-observed support limits extrapolation. Keep measured shape
 # where supported and allow 35 pixel within-region interpolation at most.
 known=np.zeros((H,W),bool);ii=ids[ok];known[v[ii],u[ii]]=True;dist=distance_transform_edt(~known)
 active=mask&(dist<43)
 # Do not include tiny isolated holes as fake observed surfaces.
 if active.sum()<200:continue
 a0=np.minimum(distance_transform_edt(active)/2.2,1.0)*np.clip((43-dist)/10.,0,1)
 alpha=np.maximum(alpha,a0.astype('f4'));depthimg[active]=Dpoly[active];labels[active]=lab
 # Geometry vertices form a separate bounded polygon, actual captured native
 # radiance on alpha texture, never connect different buildings.
 ys,xs=np.where(active);step=3;us=np.arange(max(0,xs.min()-step),min(W-1,xs.max()+step)+1,step);vs=np.arange(max(0,ys.min()-step),min(H-1,ys.max()+step)+1,step);U,V=np.meshgrid(us,vs);D=Dpoly[V,U];ray=np.stack([(U+.5-K[0,2])/K[0,0],(V+.5-K[1,2])/K[1,1],np.ones_like(U)],-1);pos=(ray*D[...,None])@R+C
 g=np.arange(U.size).reshape(U.shape);T=np.concatenate([np.stack([g[:-1,:-1],g[1:,:-1],g[:-1,1:]],-1).reshape(-1,3),np.stack([g[1:,:-1],g[1:,1:],g[:-1,1:]],-1).reshape(-1,3)])
 valid=cv2.dilate(active.astype('u1'),np.ones((7,7),'u1'))[V,U].ravel()>0;T=T[np.any(valid[T],axis=1)]
 off=sum(len(q) for q in verts);verts.append(pos.reshape(-1,3).astype('f4'));UV.append(np.stack([(U+.5)/W,1-(V+.5)/H],-1).reshape(-1,2).astype('f4'));faces.append(T+off)
 rows.append({'region':name,'samples':len(ids),'robustSamples':int(ok.sum()),'medianForwardDepthM':float(med),'medianAbsoluteFitResidualM':float(np.median(abs(Dpoly[v[ii],u[ii]]-Z[ii,2]))),'photoMaskPixels':int(active.sum()),'maskPixelsBeforeDepthLimit':int(mask.sum()),'triangleCount':len(T),'depthSupportWithinPix':43})
 print(rows[-1],flush=True)
A=cv2.resize(alpha,(Ws,Hs),interpolation=cv2.INTER_LINEAR);Image.fromarray(np.dstack([texture,np.uint8(np.clip(A,0,1)*255+.5)])).save(p/'day-801-rgba.webp','WEBP',quality=96,method=3,exact=True)
np.savez_compressed(p/'day-801-mesh-private.npz',positions=np.concatenate(verts),uv=np.concatenate(UV),triangles=np.concatenate(faces).astype('i4'))
np.savez_compressed(p/'day-801-depth-private.npz',depth=depthimg,labels=labels)
Image.fromarray(np.uint8(np.clip(alpha,0,1)*255)).save(p/'day-801-mask.png')
# Encode exact source-space forward depth for gate into 16-bit grayscale:
# 0 invalid, 0.05m quantum. This is the constructed proxy, not source depth.
Image.fromarray(np.uint16(np.clip(np.rint(depthimg/0.05),0,65535))).save(p/'day-801-depth16.png')
rep={'regions':rows,'sourcePhoto':'Supanut Arunoprayote CC BY4.0; actual late 2025 photograph','sourceTextureSize':[Ws,Hs],'actualSourceTexels':int((A>0).sum()),'totalFaces':sum(x['triangleCount'] for x in rows),'geometryLimits':'Depth support derived from stereo fusion of distinct frozen trained panoramas; bounded regional plane inference. A masked far-only candidate for novel view evaluation, not a full reconstruction. Excludes gold/lower Pearl with calibration outliers.'}
(p/'day-801-report-public.json').write_text(json.dumps(rep,indent=2));print(rep)

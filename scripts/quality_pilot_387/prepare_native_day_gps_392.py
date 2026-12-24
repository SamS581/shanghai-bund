"""Fixed, source-native day skyline geometry with a reprojected inherited depth
prior. Actual source RGB, not a multi-image color blend. All occlusion and depth
completion explicitly approximate. No held-out benchmark pixels used."""
import json,numpy as np,cv2
from PIL import Image,ImageOps
from scipy.ndimage import distance_transform_edt, median_filter, binary_fill_holes
from pathlib import Path
cv2.setNumThreads(2)
root=Path('quality-pilot-387');out=root/'native-day-gps';out.mkdir(exist_ok=True)
cal={r['sourceIndex']:r for r in json.load(open(root/'assets/day/gps-calibration-392.json'))['sources']};old=np.load(root/'skyline-anchor/skyline-stitched-mesh.npz')
# Third source captures all six landmarks, including Jin Mao visible separately.
# Its camera fit is approximate, especially vertical location. Preserve original
# photo perspective, and evaluate displacement against independent positions.
cases=[(2,[(0,580),(300,583),(650,582),(1000,581),(1200,579)],[(0,410),(140,400),(186,95),(250,400),(500,320),(670,280),(730,100),(930,300),(1200,410)]),(0,[(0,469),(200,470),(600,480),(900,481),(1200,477)],[(0,380),(100,340),(325,25),(425,280),(580,230),(700,125),(900,285),(1200,365)])]
for ix,base,upper in cases[:1]:
 s=cal[ix];im=ImageOps.exif_transpose(Image.open(root/'assets/day'/s['source'])).convert('RGB');H0=s['calibrationSize'][1];W0=1200;N=2400;M=round(N*im.height/im.width);rgb=np.asarray(im.resize((N,M),Image.Resampling.LANCZOS));a=cv2.resize(rgb,(W0,round(H0)),interpolation=cv2.INTER_AREA).astype('f4');h,w=a.shape[:2];y,x=np.mgrid[:h,:w].astype('f4')
 baseY=np.interp(x[0],[z[0] for z in base],[z[1] for z in base])[None,:];upperY=np.interp(x[0],[z[0] for z in upper],[z[1] for z in upper])[None,:]
 # Train source only: sample clear sky above the conservative upper outline,
 # then robust second-order chroma/luminance model.
 F=np.stack([np.ones_like(x),x/w,y/h,(x/w)**2,(y/h)**2,(x/w)*(y/h)],-1);skyRegion=(y<upperY-16)&(y>4)
 sm=skyRegion[::4,::4];q=F[::4,::4][sm];c=a[::4,::4][sm];good=np.ones(len(q),bool)
 for _ in range(5):
  B=np.linalg.lstsq(q[good],c[good],rcond=None)[0];err=np.max(abs(q@B-c),axis=1);good=err<max(6,np.percentile(err,86))
 delta=np.max(abs(a-F@B),axis=2)
 # Preserve narrow antennas and aperture openings; connected regions reaching
 # the real shoreline are selected. Fill only small sky speckles.
 viable=(y<baseY)&(y>20)&(delta>10.0)
 viable=cv2.morphologyEx(viable.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))>0
 n,L,stats,_=cv2.connectedComponentsWithStats(viable.astype('u1'),8);keep=np.zeros(n,bool);keep[np.unique(L[viable&(y>baseY-110)])]=True;keep&=stats[:,cv2.CC_STAT_AREA]>24;keep[0]=False;mask=keep[L]
 holes=binary_fill_holes(mask)&~mask;n,L,stats,_=cv2.connectedComponentsWithStats(holes.astype('u1'),8);small=stats[:,cv2.CC_STAT_AREA]<25;small[0]=False;mask|=small[L]
 # Force a continuous narrow real bank strip: measured in the public image.
 mask|=(y>=baseY-8)&(y<baseY)
 # Color exterior remains original, but transparency strictly from the source.
 alpha=cv2.resize(mask.astype('u1')*255,(N,M),interpolation=cv2.INTER_LINEAR)
 Image.fromarray(np.dstack([rgb,alpha])).save(out/f'day-{ix}-color.png',compress_level=4)
 # Reproject the earlier static world mesh to this source camera.
 C=np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);f=s['focalPxAt1200'];G=768;H=round(G*H0/W0);K=f/W0*G;K_y=f/H0*H;cx=s['principalAt1200'][0]/W0*G;cy=s['principalAt1200'][1]/H0*H
 pc=(old['positions']-C)@R.T;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*K+cx-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*K_y+cy-.5).astype(int);ok=(z>150)&(u>=0)&(u<G)&(v>=0)&(v<H)
 D=np.full((H,G),np.inf,'f4');np.minimum.at(D,(v[ok],u[ok]),z[ok]);D[~np.isfinite(D)]=0
 support=D>150;dist,idx=distance_transform_edt(~support,return_indices=True);dep=D[tuple(idx)]
 valid=cv2.resize(mask.astype('u1'),(G,H),interpolation=cv2.INTER_AREA)>0;active=cv2.dilate(valid.astype('u1'),np.ones((3,3),'u1'))>0
 # A small median filter suppresses isolated inherited depth spikes, not
 # global planarization. All unconstrained values remain inferred.
 dep=median_filter(dep,size=5).astype('f4');D=np.where(active,dep,0)
 yy,xx=np.mgrid[:H,:G].astype('f4');rays=np.stack([(xx+.5-cx)/K,(yy+.5-cy)/K_y,np.ones_like(xx)],-1)@R
 P=C+rays*D[...,None];IDs=np.arange(H*G).reshape(H,G);F=np.concatenate([np.stack([IDs[:-1,:-1],IDs[1:,:-1],IDs[:-1,1:]],-1).reshape(-1,3),np.stack([IDs[:-1,1:],IDs[1:,:-1],IDs[1:,1:]],-1).reshape(-1,3)]);d=D.ravel()[F];F=F[d.min(1)>150];used=np.unique(F);lut=np.full(H*G,-1,'i4');lut[used]=np.arange(len(used));uv=np.stack([(xx+.5)/G,1-(yy+.5)/H],-1).reshape(-1,2)[used]
 np.savez_compressed(out/f'day-{ix}-mesh.npz',positions=P.reshape(-1,3)[used].astype('f4'),triangles=lut[F].astype('i4'),uv=uv.astype('f4'))
 report={'publicSource':s['source'],'nativeTexture':[N,M],'opaquePixels':int((alpha>127).sum()),'depthGrid':[G,H],'priorPixels':int((support&valid).sum()),'inferredPixels':int((~support&valid).sum()),'triangles':len(F),'fitMedianPx':s['medianFitPx'],'leaveOneLandmarkOutMedianPx':s['medianLeaveOneOutPx'],'limits':'Single actual public photographic view, inherited approximate depth and pose with nearest explicit completion; not measured multiview 3D. Opaque mask is based on training image color and shoreline; test translated views.'};(out/f'day-{ix}-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

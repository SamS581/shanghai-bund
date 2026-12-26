"""Constrain a procedural floodwall LED effect with two licensed source
photographs and a third color check. Signify's public 2018 project note
identifies a waterfall *lighting effect*, so no flowing water geometry is
asserted. New 2026 independent west00/01/02 photos excluded from fitting."""
from pathlib import Path
import json,numpy as np,cv2
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'floodwall-night-1196';r=np.array(json.load(open(p/'rail-crest-current-549-private.json')));Z=np.arange(r[0,0],r[-1,0],.25);X=np.interp(Z,r[:,0],r[:,1])+.4;Ytop=np.interp(Z,r[:,0],r[:,2])-.85;Ybottom=np.full_like(Z,-5.55)
q=json.load(open(d/'registration-1196-private.json'));assert q['fitAccepted'];q3=json.load(open(p/'night-new-960/wide-pose-966-public.json'))
def project(P,q,wide=False):
 if wide:
  R=np.asarray(q['rotationWorldToCamera']);C=np.asarray(q['cameraWorldM']);f=q['focalPx'];center=np.asarray(q['size'])/2;k=0
 else:R=np.asarray(q['R']);C=np.asarray(q['cameraWorldM']);f=q['K'][0][0];center=np.asarray(q['size'])/2;k=q['radialK1']
 v=(P-C)@R.T;xy=v[...,:2]/np.maximum(v[...,2:],1e-6);xy*=1+k*np.sum(xy*xy,axis=-1,keepdims=True);return xy*f+center,v[...,2]
pts=np.stack([X,Ytop,Z],axis=-1);top,dep=project(pts,q);bottom,_=project(np.stack([X,Ybottom,Z],axis=-1),q);T,B=top,bottom
# Visible source wall line is withheld from the camera fit. Use manual
# y-coordinates in training image to validate source wall elevation.
observed=np.array([[100,800,831],[300,801,832],[500,801,830],[700,800,830],[900,799,829],[1100,799,828],[1300,798,827],[1450,797,826]],float)
valid=(dep>0)&(T[:,0]>=0)&(T[:,0]<1500)
order=np.argsort(T[valid,0]);u=T[valid,0][order];y1=T[valid,1][order];y2=B[valid,1][order]
predtop=np.interp(observed[:,0],u,y1);predbot=np.interp(observed[:,0],u,y2)
resTop=predtop-observed[:,1];resBot=predbot-observed[:,2]
# Training source 00 magenta state: rectify a simple metric wall surface,
# sample source pixels. Use only aggregate chromatic and spacing statistics.
im=np.asarray(Image.open(d/'context-00.png').convert('RGB').resize((1500,1000)),dtype='f4')/255
V=np.linspace(.17,.83,20);P=np.stack([np.broadcast_to(X[:,None],(len(Z),len(V))),Ytop[:,None]*(1-V)+Ybottom[:,None]*V,np.broadcast_to(Z[:,None],(len(Z),len(V)))],-1);uv,dep2=project(P,q);pix=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
# Magenta dominance excludes white path sweeps and amber urban reflections.
mag=np.minimum(pix[...,0],pix[...,2])-pix[...,1];bright=np.clip(mag,0,1)*np.maximum(pix[...,0],pix[...,2]);bright=np.mean(bright,axis=1);ok=valid&(np.all(dep2>0,axis=1));smooth=gaussian_filter1d(bright,3);smooth[~ok]=0
peaks,_=find_peaks(smooth,distance=6/.25,prominence=.008);peaks=peaks[ok[peaks]]
gap=np.diff(Z[peaks]);src00={'validStationRangeM':[float(Z[ok].min()),float(Z[ok].max())],'topResidualMedianPx':float(np.median(abs(resTop))),'bottomResidualMedianPx':float(np.median(abs(resBot))),'luminousPeaks':len(peaks),'peakGapMedianM':float(np.median(gap)) if len(gap) else None,'peakGapP25P75M':np.percentile(gap,[25,75]).tolist() if len(gap) else [],'brightMagentaMedianSRGB':np.median(pix[(pix[...,0]>.45)&(pix[...,2]>.35)&(mag>.15)&ok[:,None]],axis=0).tolist()}
# Wide 2026 #3 earlier photo: manually delineated visible bright curtain
# centers/edges in 1200px source image. Pose not fully accepted; use
# approximate horizontal inverse along model wall only where top aligns.
U3,Z3=project(pts,q3,True);U3*=2/3
valid3=(Z3>0)&(U3[:,0]>=0)&(U3[:,0]<1200);inds=np.argsort(U3[valid3,0]);xx=U3[valid3,0][inds];zz=Z[valid3][inds];yy=U3[valid3,1][inds]
panels=[(3,22,366),(28,46,366),(52,75,366),(80,95,366),(103,124,366),(130,151,366),(205,225,367),(233,250,367),(256,280,368),(317,341,368)]
rows=[]
for a,b,ty in panels:
 if a<xx.min() or b>xx.max():continue
 z0,z1=sorted(np.interp([a,b],xx,zz).tolist());c=(a+b)*.5;y=float(np.interp(c,xx,yy));rows.append({'centerStationM':(z0+z1)*.5,'approxWidthM':z1-z0,'topImageResidualPx':y-ty})
rows.sort(key=lambda a:a['centerStationM']);centers=np.array([a['centerStationM'] for a in rows]);gaps=np.diff(centers);wid=np.array([a['approxWidthM'] for a in rows]);src03={'panelCount':len(rows),'approxStationRangeM':[float(centers.min()),float(centers.max())],'medianPanelWidthM':float(np.median(wid)),'medianCenterGapM':float(np.median(gaps)),'medianWallTopResidualPx':float(np.median(np.abs([x['topImageResidualPx'] for x in rows]))),'limits':'Source pose was rejected overall; horizontal wall inverse approximate, only repeated spacing and aperture morphology evidence, not fixture survey.'}
# Close source #4 actually contains purple/blue LED tops; obtain display
# color without adopting its rejected pose. Reference blue phase.
i4=np.asarray(Image.open(p/'night-new-960/dvtor-2026-4.jpg').convert('RGB').resize((1200,877)),dtype='f4')/255;A=i4[859:877];select=(A[...,2]>.25)&(A[...,2]>1.45*A[...,0])&(A[...,2]>1.45*A[...,1]);rgb=np.median(A[select],axis=0);lin=np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
rep={'officialManufacturerSource':'https://www.signify.com/en-gb/our-company/news/press-releases/2018/20181121-signify-shines-dynamic-light-on-shanghais-buildings-bridges-and-rivers','photo00':'Maple Doctor CC BY-SA 4.0, https://commons.wikimedia.org/wiki/File:The_Bund_at_Night.png','source03':'DvTor8303 CC0 previously used April 2026 wide #3','source04':'DvTor8303 CC0 previously used April 2026 #4','source00':src00,'source03Metrics':src03,'source04BlueSamples':int(select.sum()),'source04BlueMedianSRGB':rgb.tolist(),'source04BlueNormalizedLinear':(lin/max(lin.max(),1e-5)).tolist(),'limits':'Animated floodwall waterfall-style LED effect documented by Signify. Aggregate panel-scale and light-color statistics from previously unreserved licensed training sources. Source00 camera local structural fit accepted but wall geometry uncertain, #3 coarse only. Colors/state and panel repetition inferred, not exact physical luminaires or real waterfalls. Three 2026 west00/01/02 entire reserves excluded.'}
(d/'floodwall-light-1197-public.json').write_text(json.dumps(rep,indent=2));(d/'panel-stations-1197-private.json').write_text(json.dumps({'source03':rows,'source00PeakStationM':Z[peaks].tolist()},indent=2));print(json.dumps(rep,indent=2))
# explicit overlay confirms actual wall projected top/bottom against source photo
pic=Image.open(d/'context-00.png').convert('RGB').resize((1500,1000));dr=ImageDraw.Draw(pic)
for yv,col in [(T,'cyan'),(B,'yellow')]:
 inds=np.flatnonzero(ok);dr.line([tuple(v) for v in yv[inds]],fill=col,width=3)
for k in peaks:
 dr.line([tuple(T[k]),tuple(B[k])],fill='white',width=2)
pic.crop((0,720,1500,900)).save(d/'floodwall-1197-fit-private.jpg',quality=94)

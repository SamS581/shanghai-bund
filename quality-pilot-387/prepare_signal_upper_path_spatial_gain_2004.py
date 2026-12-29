"""One continuous world-space gain atlas over four adjacent upper-path
sections. Calibrate only on explicit training panoramas and actual matched
training renders, using existing physical walk plane and support masks.
No private source pixels or reserve marks published."""
import json,numpy as np,warnings
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.interpolate import RegularGridInterpolator
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent
A=json.load(open(R/'connected-upper-path-section-audit-private.json'))['sections'];G={q['row']:q for q in json.load(open(R/'connected-visible-route-audit-private.json'))['records']};T={q['row']:q for q in json.load(open(R/'connected-upper-path-section-plane-fits-private.json'))};Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));cs=json.load(open(R/'upper-path-training-cameras-private.json'));parts={q['row']:q['part']for q in json.load(open(R/'northern-west-extended-camera-private.json'))};sourceRows=sorted({i for q in T.values()for i in q['trainingRows']});assert all(parts[i]=='training' for i in sourceRows) and all(q['part']=='training' and parts[q['row']]=='training' for q in cs)
imgs={i:np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB').resize((3072,1536),Image.Resampling.LANCZOS)).astype(np.float32)/255 for i in sourceRows};actual={q['key']:np.asarray(Image.open(R/f'upper-path-training-{q["key"]}-actual-private.png').convert('RGB')).astype(np.float32)/255 for q in cs}
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def enc(x):x=np.clip(x,0,1);return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def robust(rgb,valid,thr,minimum):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],rgb,np.nan),axis=0)
 diff=np.mean(abs(rgb-med),-1);ok=valid&(diff<thr);n=ok.sum(0)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(ok[...,None],rgb,np.nan),axis=0)
 return np.nan_to_num(med,nan=.5),n>=minimum,n
step=.05;xs=np.arange(-6.5+step/2,6.5,step);ys=np.arange(-4.2+step/2,4.2,step);X,Y=np.meshgrid(xs,ys)
corners=[]
for d in A:
 center=np.array(d['center']);F=np.array(d['forward']);U=np.array(d['side']);corners.extend([center+f*F+s*U for f in (-6.5,6.5) for s in (-4.2,4.2)])
corners=np.array(corners);lo=np.floor(corners.min(0)/step)*step-step;hi=np.ceil(corners.max(0)/step)*step+step;gx=np.arange(lo[0]+step/2,hi[0],step);gy=np.arange(lo[1]+step/2,hi[1],step);GX,GY=np.meshgrid(gx,gy);world=np.stack([GX,GY],-1);num=np.zeros((*GX.shape,3),np.float32);den=np.zeros(GX.shape,np.float32);materials=set();records=[];sheet=Image.new('RGB',(960,len(A)*225),'#222');draw=ImageDraw.Draw(sheet)
for k,d in enumerate(A):
 i=d['row'];center=np.array(d['center']);F=np.array(d['forward']);U=np.array(d['side']);p=np.array(d['visiblePlane']);XY=center+X[...,None]*F+Y[...,None]*U;Z=p[0]*X+p[1]*Y+p[2];W=np.stack([XY[...,0],Z,-XY[...,1]],-1)
 # Verify the mapped tile sits on actual upper path, not stair/river.
 grid=G[i]['grid'];xa=sorted({q['along']for q in grid});ya=sorted({q['side']for q in grid});M=np.zeros((len(ya),len(xa)),float)
 for q in grid:
  n=q['nav'];v=q['visible'];idx=(ya.index(q['side']),xa.index(q['along']))
  z0=p[0]*q['along']+p[1]*q['side']+p[2]
  if n and n['name']==d['objectName'] and abs(n['z']-z0)<.09:M[idx]=1.
  if v and v['name']==d['objectName'] and v.get('material'):materials.add(v['material'])
 surface=RegularGridInterpolator((ya,xa),M,bounds_error=False,fill_value=0)(np.stack([Y,X],-1))>.95
 S=[];V=[]
 for j in T[i]['trainingRows']:
  im=imgs[j];h,w=im.shape[:2];ray=W-C[j];dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);l=ray@rot[j];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));x=(theta/(2*np.pi)+.5)*w-.5;y=np.clip((.5-e/np.pi)*h-.5,0,h-1)
  a=np.stack([map_coordinates(im[:,:,c],[y,x],order=1,mode='wrap',prefilter=False) for c in range(3)],-1);val=a.mean(-1);chrom=a.max(-1)-a.min(-1);valid=(ray[...,1]<-.13)&(dist<34)&(dist>2.5)&(chrom<.16)&(val>.23)&(val<.84)
  S.append(a);V.append(valid)
 source,sg,sn=robust(np.stack(S),np.stack(V),.045,3)
 P=[];PV=[]
 for q in cs:
  if abs(q['section']-i)>6:continue
  j=q['row'];im=actual[q['key']];h,w=im.shape[:2];v=(W-C[j])@np.asarray(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v[...,:2]/np.maximum(v[...,2,None],.001);a=np.stack([map_coordinates(im[:,:,c],[xy[...,1]-.5,xy[...,0]-.5],order=1,mode='constant',cval=0,prefilter=False) for c in range(3)],-1);valid=(v[...,2]>1)&(xy[...,0]>3)&(xy[...,0]<w-3)&(xy[...,1]>3)&(xy[...,1]<h-3)&(a.mean(-1)>.23)&(a.mean(-1)<.86)&(a.max(-1)-a.min(-1)<.18);P.append(a);PV.append(valid)
 prior,pg,pn=robust(np.stack(P),np.stack(PV),.055,2);core=sg&pg&surface
 ratio=np.clip(lin(source)/np.maximum(lin(prior),.045),.52,1.45);weight=gaussian_filter(core.astype(float),1.25);num0=np.stack([gaussian_filter(np.where(core,ratio[...,j],0.),1.25)for j in range(3)],-1);f=num0/np.maximum(weight[...,None],.0001)
 confidence=np.clip((weight-.25)/.55,0,1);confidence*=np.clip((4.2-abs(Y))/.35,0,1)*np.clip((6.5-abs(X))/.45,0,1);gain=np.clip(1+confidence[...,None]*.78*(f-1),.64,1.32)
 # Blend overlapping section contributions onto one coherent world atlas.
 coord=world-center;along=coord@F;side=coord@U;u=(along-xs[0])/step;v=(side-ys[0])/step;blend=map_coordinates(confidence,[v,u],order=1,mode='constant',cval=0,prefilter=False).astype(np.float32)
 for j in range(3):
  value=map_coordinates(gain[:,:,j],[v,u],order=1,mode='constant',cval=1,prefilter=False);num[:,:,j]+=blend*(value-1)
 den+=blend
 rec=dict(row=i,trainingSourceViews=len(S),matchedTrainingActualViews=len(P),corePixels=int(core.sum()),weightedAreaM2=float(confidence.sum()*step*step),meanGainRGB=np.mean(gain[confidence>.8],0).tolist() if np.any(confidence>.8) else [],surfaceSupportPixels=int(surface.sum()));records.append(rec);print(rec,flush=True)
 for j,(lab,a) in enumerate([('source consensus',source),('matched training actual',prior),('bounded spatial material gain',enc(lin(prior)*gain))]):
  z=np.where(core[...,None],a,.07);pic=Image.fromarray(np.uint8(np.clip(z*255,0,255)));sheet.paste(pic.resize((320,200)),(320*j,225*k+20));draw.text((320*j+3,225*k+3),f'{i}: {lab}',fill='white')
result=1+num/np.maximum(den[...,None],1.);result=np.clip(result,.64,1.32)
# Rounding neutral gain exactly 1 outside all measured material support.
Image.fromarray(np.uint8(np.rint(np.clip(result/1.5,0,1)*255))).save(R/'upper-path-spatial-gain-atlas-private.png')
out=dict(objectName=A[0]['objectName'],worldMin=lo.tolist(),worldMax=hi.tolist(),dimensions=[len(gx),len(gy)],encodingScale=1.5,atlasStepM=step,weightedAreaM2=float(np.minimum(den,1).sum()*step*step),changedPixels=int((np.mean(abs(result-1),-1)>.035).sum()),sections=records,materials=sorted(materials),limits='Bounded blend of actual matched training render color gains on existing source-supported visible upper path. No replacement plane, raw photo layer or geometry movement; independent actual photos needed.')
assert out['changedPixels']>1000 and out['weightedAreaM2']>5
(R/'upper-path-spatial-gain-atlas-private.json').write_text(json.dumps(out,indent=2));sheet.save(R/'upper-path-spatial-gain-training-private.jpg',quality=93)
print('atlas',out['dimensions'],'weighted area',out['weightedAreaM2'],'changed pixels',out['changedPixels'],'materials',len(out['materials']),flush=True)

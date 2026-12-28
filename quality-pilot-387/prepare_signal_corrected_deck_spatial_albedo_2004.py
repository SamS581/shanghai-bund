"""Estimate a bounded spatial *material correction* from independently
corroborated source ground colors and actual matched training-only renders.
Use corrected measured deck plane, retain relief/texture and fall back to
existing material where evidence is weak. No reserved photo is read."""
import numpy as np,json,warnings
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent
D=json.load(open(R/'south-native-pavement-atlas-private.json'));Q=np.load(R/'south-corrected-deck-training-ortho-private.npz');C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'corrected-deck-close-training-camera-private.json'))}
X,Y=np.meshgrid(Q['x'],Q['y']);center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(D['plane']);XY=center+X[...,None]*F+Y[...,None]*U;Z=(XY-center)@plane[:2]+plane[2]+.07;W=np.stack([XY[...,0],Z,-XY[...,1]],-1)
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def enc(x):x=np.clip(x,0,1);return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def robust(rgb,valid,thr,minimum):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],rgb,np.nan),axis=0)
 diff=np.mean(abs(rgb-med),-1);ok=valid&(diff<thr);n=ok.sum(0)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(ok[...,None],rgb,np.nan),axis=0)
 return np.nan_to_num(med,nan=.5),n>=minimum,n
S=Q['rgb'];V=Q['valid'];lum=S.mean(-1);chrom=S.max(-1)-S.min(-1);V=V&(lum>.24)&(lum<.78)&(chrom<.14)
src,sv,support=robust(S,V,.040,3)
actual=[];av=[]
for i in [78,80,82]:
 q=cs[i];assert q['part']=='training';im=np.asarray(Image.open(R/f'corrected-deck-close-training{i}-geometry-actual-private.png').convert('RGB')).astype(float)/255;h,w=im.shape[:2];v=(W-C[i])@np.asarray(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]
 # Pixel-center convention consistent with the training camera ray model.
 p=np.stack([map_coordinates(im[:,:,k],[xy[...,1]-.5,xy[...,0]-.5],order=1,mode='constant',cval=0,prefilter=False) for k in range(3)],-1)
 valid=(v[...,2]>1)&(xy[...,0]>3)&(xy[...,0]<w-3)&(xy[...,1]>3)&(xy[...,1]<h-3)&(p.mean(-1)>.24)&(p.mean(-1)<.82)&(p.max(-1)-p.min(-1)<.18)
 actual.append(p);av.append(valid)
A,ag,ar=robust(np.stack(actual),np.stack(av),.045,2)
core=sv&ag
ratio=lin(src)/np.maximum(lin(A),.045)
ratio=np.clip(ratio,.55,1.35)
# Smooth constrained local material gain, not an image pasted onto plane.
weight=gaussian_filter(core.astype(float),1.6);num=np.stack([gaussian_filter(np.where(core,ratio[...,k],0.),1.6)for k in range(3)],-1);f=num/np.maximum(weight[...,None],.0001)
confidence=np.clip((weight-.35)/.48,0,1);confidence*=np.clip((5-abs(Y))/.30,0,1)*np.clip(np.minimum(X-D['startAlong'],D['startAlong']+D['length']-X)/.30,0,1)
gain=1+confidence[...,None]*.72*(f-1);gain=np.clip(gain,.64,1.25)
# Encode gain in RGB texture with 0..1 mapping (gain=encoded*1.5).
Image.fromarray(np.uint8(np.clip(gain/1.5,0,1)*255)).save(R/'south-corrected-deck-spatial-albedo-gain-private.png')
info=dict(center=D['center'],forward=D['forward'],side=D['side'],width=D['width'],length=D['length'],startAlong=D['startAlong'],trainingSourceViews=len(S),matchedTrainingActualViews=len(actual),rawCorePixels=int(core.sum()),weightedAreaM2=float(confidence.sum()*.025*.025),meanRGBGain=np.mean(gain[confidence>.8],0).tolist() if np.any(confidence>.8) else [],encodingScale=1.5,limits='Bounded spatial albedo gain from corrected-plane corroborated source and actual training renders; not raw photo overlay, independent actual verification required.')
assert core.sum()>1000
(R/'south-corrected-deck-spatial-albedo-private.json').write_text(json.dumps(info,indent=2))
sheet=Image.new('RGB',(960,245),'#222');d=ImageDraw.Draw(sheet)
for k,(lab,a) in enumerate([('source consensus',src),('actual matched training color',A),('constrained gained color',enc(lin(A)*gain))]):
 b=np.where(core[...,None],a,.07);im=Image.fromarray(np.uint8(np.clip(b,0,1)*255));sheet.paste(im.resize((320,200)),(320*k,25));d.text((320*k+4,4),lab,fill='white')
sheet.save(R/'south-corrected-deck-spatial-albedo-training-proof-private.jpg',quality=93)
print(info,flush=True)

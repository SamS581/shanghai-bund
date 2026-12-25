"""Actual archive night close views of solid measured Customs clock and
shaft faces. Explicit source corner alignment, separate dial mask. Transfer
historical high-frequency structure and illumination gradients into 2025
color/brightness reference. North face uses separately scaled historic
radiance, no claim of modern observed northern lighting."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'customs-night-flank-909';out=p/'customs-tower-night-949';out.mkdir(exist_ok=True)
Q=json.load(open(d/'camera-910-private.json'));F={'clock':json.load(open(p/'customs-south-clock-592/tower-shell-fit-611-private.json'))['fit'],'shaft':json.load(open(p/'customs-south-clock-592/lower-shaft-fit-612-private.json'))}
# 1500x1000 source controls, top u0/u1 then bottom u1/u0, physical 617 UVs.
quads={
 ('north-train','clock-east'):[[704,258],[667,277],[661,377],[701,356]],
 ('north-train','clock-north'):[[806,272],[704,258],[701,356],[807,366]],
 ('south-train','clock-east'):[[484,220],[426,177],[423,274],[484,313]],
 ('south-train','clock-south'):[[426,177],[327,191],[320,291],[423,274]],
 ('north-train','shaft-east'):[[694,395],[642,418],[640,484],[694,472]],
 ('north-train','shaft-north'):[[823,414],[694,395],[694,472],[825,492]],
 ('south-train','shaft-east'):[[501,337],[426,304],[423,380],[499,421]],
 ('south-train','shaft-south'):[[426,304],[301,324],[300,391],[423,380]]}
W,H=640,640
def linear(v):return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
def srgb(v):return np.clip(np.where(v<=.0031308,v*12.92,1.055*np.maximum(v,0.)**(1/2.4)-.055),0.,1.)
rows={};raw={}
for (key,face),pts in quads.items():
 q=Q[key];assert q['role']=='training colors only'
 rgb=np.asarray(Image.open(d/q['file']).convert('RGB'));h,w=rgb.shape[:2];src=np.array(pts,'f4')*np.array([w/1500,h/1000],'f4');dst=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],'f4');T=cv2.getPerspectiveTransform(src,dst);A=cv2.warpPerspective(rgb,T,(W,H),flags=cv2.INTER_CUBIC).astype('f4')/255
 yy,xx=np.mgrid[:H,:W];u=(xx+.5)/W;v=1-(yy+.5)/H;alpha=np.clip(np.minimum.reduce([u,1-u,v,1-v])/.035,0,1)
 if face.startswith('clock'):
  fit=F['clock'];hw=fit['halfWidthsM'][1] if face.endswith(('east','west')) else fit['halfWidthsM'][0]
  # Separate measured clock disk still supplies time markings and rim.
  radiusX=3.13/(2*hw);radiusY=3.20/(fit['topHeightM']-fit['bottomHeightM']);r=((u-.5)/radiusX)**2+((v-.54)/radiusY)**2
  alpha*=np.clip((r-1)/.18,0,1)
  dial=((A[...,0]>.82)&(A[...,1]>.74)&(A[...,2]>.43)&(r<1.13)).astype('u1');dial=cv2.dilate(dial,np.ones((7,7),'u1'));alpha*=np.clip(cv2.distanceTransform(1-dial,cv2.DIST_L2,3)/6.,0.,1.)
 else:
  # Lower pilaster/roof overlap, especially near the clock shaft base.
  # Keep only visible upper and mid-wall; fade bottom 12–25% instead
  # of transferring the foreground cornice onto the recessed shaft.
  cutoff=.12 if face.endswith('north') else .19
  alpha*=np.clip((v-cutoff)/.10,0,1)*np.clip((.99-v)/.16,0,1)
  # Exclude projecting foreground pavilions visibly overlapping shaft.
  if face.endswith('east'):bad=(u>.54)&(v<.43)
  elif face.endswith('north'):bad=(u>.84)&(v<.35)
  else:bad=((u<.23)&(v<.35))|((u>.43)&(v<.42))
  alpha*=np.clip(cv2.distanceTransform((~bad).astype('u1'),cv2.DIST_L2,3)/12.,0.,1.)
 raw[(key,face)]=(linear(A),alpha)
 rows[key+' '+face]={'sourceNativeQuadAreaPx':float(cv2.contourArea(src)),'supportedTexels':int((alpha>.5).sum()),'sourceCorners1500':pts}
# robust per-source colour gain matched to existing modern east face
gain={}
for key in ['north-train','south-train']:
 ratios=[]
 for kind in ['clock','shaft']:
  face=kind+'-east';a,al=raw[(key,face)];m=np.asarray(Image.open(p/'customs-tower-native-614'/(face+'-night-659.png')).resize((W,H),Image.Resampling.LANCZOS),dtype='f4')/255;ml=linear(m[...,:3]);good=(al>.8)&(m[...,3]>.8)&(a[...,0]<.93)&(ml[...,0]>.025)
  old=np.median(a[good],axis=0);modern=np.median(ml[good],axis=0)
  ratios.append(np.clip(modern/np.maximum(old,.004),.26,1.8))
 gain[key]=np.median(ratios,axis=0);print(key,'gain',gain[key])
results={}
for face in [kind+'-'+f for kind in ['clock','shaft'] for f in ['east','north','south']]:
 keys=[key for key in ['north-train','south-train'] if (key,face) in raw];gl=[];als=[]
 for key in keys:
  a,al=raw[key,face];gl.append(np.clip(a*gain[key],0,1));als.append(al)
 # East two source faces: use steeper visible face photo where available.
 # South source east is broader than north source east in this pair.
 idx=1 if len(gl)==2 else 0;old=gl[idx];al=als[idx]
 if len(gl)==2:
  alt=1-idx;v=als[alt]>al;old=np.where(v[...,None],gl[alt],old);al=np.maximum(al,als[alt])
 modernPath=p/'customs-tower-native-614'/(face+'-night-659.png')
 if face.startswith('shaft'):
  # Rectified visible strip centres re-map to the three actual measured
  # recessed window locations on 617 (not a free viewer-dependent shift).
  observed={'shaft-east':[.28,.47,.66],'shaft-north':[.26,.45,.65],'shaft-south':[.29,.49,.69]}[face]
  xu=np.interp(np.linspace(0,1,W),[0,.3335,.5405,.743,1],[0,*observed,1]).astype('f4')*(W-1);xr,yr=np.meshgrid(xu,np.arange(H,dtype='f4'))
  old=cv2.remap(old,xr,yr,cv2.INTER_LINEAR);al=cv2.remap(al,xr,yr,cv2.INTER_LINEAR)
 if modernPath.exists():
  m=np.asarray(Image.open(modernPath).resize((W,H),Image.Resampling.LANCZOS),dtype='f4')/255;modern=linear(m[...,:3]);ma=m[...,3]
  # Modern light pattern remains the dominant guide. Old close source
  # contributes sharp detail and a bounded low-frequency gradient.
  blur=cv2.GaussianBlur(old*al[...,None],(0,0),5.)/np.maximum(cv2.GaussianBlur(al,(0,0),5.)[...,None],.02)
  detail=np.clip((old+.018)/(blur+.018),.58,1.70)
  known=(ma>.2)[...,None]
  if face.startswith('shaft'):
   ml=cv2.GaussianBlur(modern*ma[...,None],(0,0),24.)/np.maximum(cv2.GaussianBlur(ma,(0,0),24.)[...,None],.02)
   ratio=np.clip((ml+.03)/(blur+.03),.62,1.42)
   mix=np.where(known,np.clip(old*(.80+.20*ratio),0,1),old)
  else:mix=np.where(known,np.clip(modern*detail**.68*.70+old*.30,0,1),old)
  # Never paint source clock disk even when modern alpha has a hole.
 else:mix=old
 rgba=np.dstack([(srgb(mix)*255+.5).astype('u1'),(al*255+.5).astype('u1')]);Image.fromarray(rgba).save(out/(face+'-949-rgba.png'))
 results[face]={'sources':keys,'supportedTexels':int((al>.5).sum()),'coverage':float((al>.5).mean()),'modernReference':modernPath.exists()}
grid=Image.new('RGB',(1920,1320),'#141414');g=ImageDraw.Draw(grid)
for i,(face,q) in enumerate(results.items()):
 im=Image.open(out/(face+'-949-rgba.png'));x=i%3*640;y=i//3*660;grid.paste(im,(x,y),im.getchannel('A'));g.text((x+8,y+642),face+' | historical detail / bounded modern color',fill='white')
grid.save(out/'atlas-949-proof-private.jpg',quality=95);(out/'atlas-949-public.json').write_text(json.dumps({'sources':rows,'faces':results,'modernColorGain':{k:v.tolist() for k,v in gain.items()},'limits':'Manual visible quad alignment on measured physical face UVs. Historical close detail and modern low-frequency colors, not exact 2025 north lighting. Dial and uncertain lower shaft occlusion masked. No whole-photo reserve colors.'},indent=2));print(results)

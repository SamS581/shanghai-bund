"""Visually qualified light granite and dark stripe interiors from the
actual original-resolution corrected day patches. Crop away visible seams,
remove low-frequency capture lighting, retain actual local contrast and
metric texture scale. Separate physical material style for light/dark stone."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387/north-context-1016/active-day-1104/original-granite-1336');out=p/'material-1338';out.mkdir(exist_ok=True);R=json.load(open(p/'report-1336-public.json'));N=100;step=R['texelM']
# Actual source proof explicitly reviewed; visible upper grout edges in
# patches 0,5,10 cropped away. Dark polished bands distinguished from
# paler granite by actual source photographs, not an inferred color label.
S={'light':[(0,14,25),(5,14,25),(7,10,15),(8,14,12),(9,14,12),(10,14,27)],'dark':[(2,14,13),(3,12,13),(4,14,13)]}
rep={};proof=Image.new('RGB',(1200,600),'#222');dr=ImageDraw.Draw(proof)
for j,(kind,refs) in enumerate(S.items()):
 patches=[];rows=[]
 for i,(k,x,y) in enumerate(refs):
  a=np.asarray(Image.open(p/f'patch-{k:02d}-private.png').convert('RGB'))[y:y+N,x:x+N];assert a.shape==(N,N,3);c=a.astype('f4')/255;lin=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4);L=lin@np.array([.2126,.7152,.0722]);lo=gaussian_filter(L,9);T=np.clip(L/np.maximum(lo,.02),.65,1.35);T/=np.mean(T);patches.append(T)
  rows.append({'patchIndex':k,'source':R['patches'][k]['source'],'pixelCrop':[x,y,N,N],'relativeRMS':float(T.std()),'sRGBMedian':np.median(c.reshape(-1,3),axis=0).tolist()})
  im=Image.fromarray(a).resize((190,190),Image.Resampling.NEAREST);proof.paste(im,(200*i,300*j));dr.text((200*i+3,300*j+194),kind+' '+str(k),fill='white')
 nr=2 if kind=='light' else 1;nc=3;over=14;H=nr*N-(nr-1)*over;W=nc*N-(nc-1)*over;A=np.zeros((H,W),'f4');WT=np.zeros_like(A);t=.5-.5*np.cos(np.linspace(0,np.pi,over))
 for k,T in enumerate(patches):
  T=np.rot90(T,k%4);ix=k%nc;iy=k//nc;x=ix*(N-over);y=iy*(N-over);wx=np.ones(N);wy=np.ones(N)
  if ix:wx[:over]=t
  if ix<nc-1:wx[-over:]=t[::-1]
  if iy:wy[:over]=t
  if iy<nr-1:wy[-over:]=t[::-1]
  wt=wy[:,None]*wx[None,:];A[y:y+N,x:x+N]+=T*wt;WT[y:y+N,x:x+N]+=wt
 A/=np.maximum(WT,1e-8);A=np.concatenate([A,A[:,::-1]],1);A=np.concatenate([A,A[::-1,:]],0);A/=np.mean(A);fn=kind+'-relative-1338.png';Image.fromarray(np.uint8(np.clip(A*.5,0,1)*255+.5)).save(out/fn)
 rep[kind]={'file':fn,'patches':rows,'textureSize':[A.shape[1],A.shape[0]],'tileExtentM':[A.shape[1]*step,A.shape[0]*step],'relativeRMS':float(A.std()),'medianSourceRGB':np.median([r['sRGBMedian'] for r in rows],axis=0).tolist()}
proof.save(out/'selected-interiors-1338-private.jpg',quality=94);(out/'material-1338-public.json').write_text(json.dumps({'materials':rep,'limits':'Actual original high-resolution public daylight training textures, corrected metric scale, visibly joint-free interiors (grout omitted). Relative diffuse variation only; existing physical stripe geometry and BRDF preserved. No exact per-slab spatial reconstruction.'},indent=2));print({k:(v['relativeRMS'],v['tileExtentM'],v['medianSourceRGB'])for k,v in rep.items()},flush=True)

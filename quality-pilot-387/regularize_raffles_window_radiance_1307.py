"""Alternative to blurry dusk projected facade patches: reconstruct fixed
window-bay radiance cells from MULTIPLE training source atlas colors.
The 50 published floors and ~1.75m inferred bay spacing give physical
structure; exact bay count and window lighting are not known. No holdout
colors or target camera projection used. Store inferred regularization and
measured support separately, retain previous unobserved material elsewhere."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');d=p/'raffles-atlas-1264';out=p/'raffles-cell-radiance-1307';out.mkdir(exist_ok=True)
info=json.load(open(d/'atlas-1264-public.json'));fallback=json.load(open(p/'raffles-sharp-fallbacks-1266/fallback-1266-public.json'));F={q['file']:q for q in fallback['faces']};rows=[];proof=[]
for row in info['rows']:
 file=row['file'];A=np.asarray(Image.open(d/file).convert('RGBA'),'f4')/255;h,w=A.shape[:2];ncol=max(2,round(row['lengthM']/1.75));nrow=50;nx,ny=ncol*16,nrow*24;Y,X=np.mgrid[:ny,:nx];u=(X+.5)/nx;v=(Y+.5)/ny;U=u*ncol;V=v*nrow;I=np.floor(U).astype(int);J=np.floor(V).astype(int);uf=U-I;vf=V-J
 # Each low-resolution measured cell supports approximate room-scale
 # physical radiance. Preserve spatial pattern from source, no random
 # changes to which rooms were on. Require observed support fraction.
 med=np.zeros((nrow,ncol,3),'f4');lit=med.copy();dark=med.copy();support=np.zeros((nrow,ncol),'f4')
 for j in range(nrow):
  for i in range(ncol):
   x0,x1=round(w*i/ncol),round(w*(i+1)/ncol);y0,y1=round(h*j/nrow),round(h*(j+1)/nrow)
   Q=A[y0:y1,x0:x1];M=Q[...,3]>.9
   if not M.size or M.mean()<.5 or int(M.sum())<4:continue
   c=Q[...,:3][M];lum=c@np.array([.2126,.7152,.0722]);lo,hi=np.percentile(lum,[28,72]);med[j,i]=np.median(c,axis=0);lit[j,i]=np.median(c[lum>=hi],axis=0);dark[j,i]=np.median(c[lum<=lo],axis=0);support[j,i]=M.mean()
 ok=support[J,I]>.5;cc=med[J,I];br=lit[J,I];dc=dark[J,I]
 # Stronger actual bright cells keep measured local luminance contrast.
 # Window depth is visual, with narrow dark metal mullions and horizontal
 # slab band. Less than source magnitude is invented by geometry/material.
 fm=(uf<.055)|(uf>.945);slab=(vf<.12)|(vf>.95);inner=np.clip(np.sin(np.pi*np.clip((vf-.12)/.83,0,1)),0,1);c=.50*cc+.38*br+.12*dc;c=(.90+.10*inner[...,None])*c
 c[fm]=(.77*dc+.23*cc)[fm];c[slab]=(.64*dc+.36*cc)[slab]
 # Modest brightness preservation on each measured cell, to avoid changing
 # the facade palette while introducing actual fixed architectural divisions.
 for j,i in np.argwhere(support>.5):
  Z=c[j*24:(j+1)*24,i*16:(i+1)*16];v0=Z.mean((0,1));Z*=np.clip(med[j,i]/np.maximum(v0,.02),.82,1.16)
 # Retain broad source color gradients; new grid provides coherent edges.
 raw=cv2.resize(A[...,:3],(nx,ny),interpolation=cv2.INTER_LINEAR);rawAlpha=cv2.resize(A[...,3],(nx,ny),interpolation=cv2.INTER_LINEAR);m=ok&(rawAlpha>.7)
 rgb=np.clip(.78*c+.22*raw,0,1);rgba=np.uint8(np.clip(np.concatenate([rgb*m[...,None],m[...,None]],-1)*255+.5,0,255))
 Image.fromarray(rgba).save(out/file)
 rr={'tower':row['tower'],'face':row['face'],'file':file,'modeledFloorRows':nrow,'inferredBayCount':ncol,'sourceSupportedCells':int((support>.5).sum()),'cellCount':nrow*ncol,'supportedTexels':int(m.sum()),'sourceAtlasTexels':row['twoViewTexels']};rows.append(rr)
 print(rr,flush=True)
 a=Image.open(d/file).convert('RGBA');b=Image.fromarray(rgba);a.thumbnail((130,370));b.thumbnail((130,370));proof.append((row,a,b))
pic=Image.new('RGB',(1000,400*((len(proof)+2)//3)),'#222');dr=ImageDraw.Draw(pic)
for i,(row,a,b) in enumerate(proof):
 x=i%3*333;y=i//3*400;pic.paste(a,(x,y),a);pic.paste(b,(x+145,y),b);dr.text((x+4,y+378),f"{row['tower']} {row['face']} source | cells",fill='white')
pic.save(out/'atlas-1307-proof-private.jpg',quality=94)
rep={'rows':rows,'sourceSupportedCells':sum(q['sourceSupportedCells'] for q in rows),'modeledCells':sum(q['cellCount'] for q in rows),'limits':'Source-derived fixed physical UV room-scale radiance, not observed exact window frame or occupancy. Unseen cells transparent and fallback unchanged. Dusk only; true rendered validation required.'};(out/'atlas-1307-public.json').write_text(json.dumps(rep,indent=2));print(rep['sourceSupportedCells'],rep['modeledCells'])

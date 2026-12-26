"""Extract physical near-field lantern silhouette and day material color
evidence from three same-object public TRAIN photos with native resolution.
No whole-photo reserve data. Dark rim, tapered lens and stone cap color
are observed; source display radiance is not absolute albedo."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import binary_fill_holes,median_filter
p=Path('quality-pilot-387/north-context-1016/active-day-1104');out=p/'near-lamp-stone-1320';out.mkdir(exist_ok=True)
# Native source coordinates, three consecutive public day-training frames.
# ROIs manually isolated in actual images (1536x1152); do not sample people.
R={
3:{'head':[901,392,963,477],'glass':[925,413,941,445],'frame':[918,412,925,447],'cap':[893,655,972,661],'body':[898,676,960,724]},
4:{'head':[978,384,1045,474],'glass':[1003,405,1021,442],'frame':[996,407,1003,445],'cap':[967,658,1043,665],'body':[974,682,1031,735]},
5:{'head':[1168,370,1246,471],'glass':[1191,393,1216,435],'frame':[1184,397,1191,439],'cap':[1153,692,1260,700],'body':[1156,722,1246,775]}}
rows=[];profiles=[];pixels={k:[] for k in ['glass','frame','cap','body']};proof=Image.new('RGB',(1200,600),'#222');dr=ImageDraw.Draw(proof);ts=np.linspace(.03,.97,24)
for ii,(i,r) in enumerate(R.items()):
 im=Image.open(p/f'north-day-{i}.png-private.bin').convert('RGB');I=np.asarray(im,'f4')/255;x0,y0,x1,y1=r['head'];c=I[y0:y1,x0:x1];lum=c@np.array([.2126,.7152,.0722]);sky=np.median(np.r_[lum[:,0:5].ravel(),lum[:,-5:].ravel()]);m=(lum<sky*.77).astype('u1');m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),'u1'));n,l,st,cen=cv2.connectedComponentsWithStats(m,8);k=1+np.argmax(st[1:,4]);m=binary_fill_holes(l==k)
 # Head silhouette extends down to narrow shaft. Estimate its bottom where
 # dark cap/lens width returns to pole width; keep cap and tapered collar.
 W=np.sum(m,axis=1);ys=np.flatnonzero(W>max(4,W.max()*.23));lo,hi=int(ys.min()),int(ys.max());# source row lo is cap top, hi collar bottom
 # Exclude pole below taper; smallest selected t redistributes narrow tail.
 width=W[lo:hi+1];mx=float(np.max(width));y=(np.arange(len(width))+.5)/len(width);prof=np.interp(1-ts,y,width/mx);profiles.append(prof)
 # Photometric samples use manual rectangles, additionally exclude extreme
 # dark/bright pixels from glass and extreme sky from black frame.
 q={}
 for key in pixels:
  a,b,c0,e=r[key];v=I[b:e,a:c0].reshape(-1,3);Y=v@np.array([.2126,.7152,.0722]);qlo,qhi=np.quantile(Y,[.2,.8]);valid=(Y>=qlo)&(Y<=qhi);v=v[valid]
  if key=='glass':v=v[(v.mean(1)>.30)&(v.mean(1)<.78)]
  if key=='frame':v=v[v.mean(1)<.42]
  assert len(v)>5,(key,i)
  pixels[key].append(v);q[key]=np.median(v,axis=0).tolist()
 # Show actual source crop with mask contour and color regions, no synthetic image.
 display=im.crop((x0-30,y0-15,x1+30,y1+360));g=ImageDraw.Draw(display)
 contours,_=cv2.findContours(m.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 for contour in contours:
  g.line([tuple(np.asarray(x[0])+[30,15]) for x in contour],fill='lime',width=1)
 for key,color in [('glass','cyan'),('frame','orange'),('cap','yellow'),('body','magenta')]:
  x,y,X,Y=r[key];g.rectangle((x-x0+30,y-y0+15,X-x0+30,Y-y0+15),outline=color,width=1)
 display.thumbnail((390,560));proof.paste(display,(ii*400,0));dr.text((ii*400+4,565),f"training source {i}; actual silhouette / samples",fill='white')
 rows.append({'sourceIndex':i,'headWidthNativePx':mx,'headHeightNativePx':len(width),'headTopBottomNativeY':[y0+lo,y0+hi],'headCenterNativeX':float(x0+np.median(np.where(m)[1])),'sourceWidthHeightRatio':mx/len(width),'localSkyMedian':float(sky),'headWidthProfile':prof.tolist(),'sampleRGB':q})
A=np.array(profiles);avg=np.median(A,axis=0);palette={k:np.median([q['sampleRGB'][k] for q in rows],axis=0).tolist() for k in pixels};r={'rows':rows,'normalizedHeightBottomToTop':ts.tolist(),'medianNormalizedHeadWidth':avg.tolist(),'medianWidthHeightRatio':float(np.median([q['sourceWidthHeightRatio'] for q in rows])),'paletteSRGB':palette,'limits':'Three closely spaced training photos of one visible lantern/pier style. Image-space silhouette only, not exact 3D cross-section survey. Source color is observed display radiance not calibrated albedo; other fixtures may differ. Whole-photo appearance reserves excluded.'};(out/'measure-1320-public.json').write_text(json.dumps(r,indent=2));proof.save(out/'measurement-1320-private.jpg',quality=93);print(r,flush=True)

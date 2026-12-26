"""Replace stretched daytime sky only on angular directions actually seen
in six existing public TRAIN photographs. World-aligned calibrated rays,
conservative manual sky boundaries plus brightness/color gate, two-view
agreement and feathered transition to existing overcast dome elsewhere.
No whole-photo holdout colors used to build map; evaluate separately."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
p=Path('quality-pilot-387');root=p/'north-context-1016/active-day-1104';out=root/'native-day-sky-1324';out.mkdir(exist_ok=True)
Q=json.load(open(p/'day-train-pose-1140/source-poses-1140-private.json'));B=Path('release382/Full-scene');m=json.load(open(B/'scene-manifest.json'));old=np.asarray(Image.open(B/m['environment']['overcastDaySky']['file']).convert('RGB'),'f4')/255
# Bound angular sampling to actual sky at upper native image coordinates.
# Each conservative polygon omits lower skyline, tree crowns, and nearest
# lamp heads. Thin antenna omitted via luminance gate + erosion.
POLY={
0:[[0,0],[1535,0],[1535,340],[1320,382],[550,400],[420,255],[0,190]],
1:[[0,0],[1535,0],[1535,160],[1400,175],[1350,365],[465,385],[355,260],[0,185]],
2:[[0,0],[1535,0],[1535,180],[1400,220],[1250,330],[440,405],[335,280],[0,190]],
3:[[0,0],[1535,0],[1535,180],[1400,240],[1220,380],[430,395],[310,280],[0,200]],
4:[[0,0],[1535,0],[1535,170],[1405,200],[1290,350],[490,390],[355,275],[0,185]],
5:[[0,0],[1535,0],[1535,345],[1320,365],[490,390],[360,270],[0,190]]}
W,H=3072,1536;Y,X=np.mgrid[:H//2,:W].astype('f4');az=(X+.5)/W*2*np.pi;el=(.5-(Y+.5)/H)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1).astype('f4')
sumc=np.zeros(ray.shape,'f4');sumw=np.zeros(ray.shape[:2],'f4');count=np.zeros(ray.shape[:2],'u1');sources=[];proof=Image.new('RGB',(1200,640),'#222');dr=ImageDraw.Draw(proof)
def load_src(i):
 q=Q[str(i)];im=np.asarray(Image.open(root/f'north-day-{i}.png-private.bin').convert('RGB'),'f4')/255;h,w=im.shape[:2];assert (w,h)==(1536,1152);M=np.zeros((h,w),'u1');cv2.fillPoly(M,[np.asarray(POLY[i],'i4')],1);lum=im@np.array([.2126,.7152,.0722]);mask=(M>0)&(lum>.60)&(im.max(-1)-im.min(-1)<.19)&(im[...,2]>im[...,0]-.10);mask=cv2.erode(mask.astype('u1'),np.ones((11,11),'u1'))>0
 return q,im,mask
def project(q,im,M):
 h,w=M.shape;fx,fy,cx,cy=np.asarray(q['Knormalized'])*[w,h,w,h];z=ray@np.asarray(q['R'],'f4').T;front=z[...,2]>.08;uv=z[...,:2]/np.maximum(z[...,2,None],.08);u=uv[...,0]*fx+cx;v=uv[...,1]*fy+cy
 c=cv2.remap(im,u.astype('f4'),v.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);mask=cv2.remap(M.astype('u1'),u.astype('f4'),v.astype('f4'),cv2.INTER_NEAREST)>0;dist=distance_transform_edt(M).astype('f4');d=cv2.remap(dist,u.astype('f4'),v.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);ok=front&mask&(el>.025);wt=np.minimum(d/85,1)*np.maximum(z[...,2],0)**3*ok
 return c,wt,ok
for i in range(6):
 q,im,M=load_src(i);c,wt,ok=project(q,im,M);sumc+=c*wt[...,None];sumw+=wt;count+=ok;sources.append({'sourceIndex':i,'skyPixelsNative':int(M.sum()),'skyAngularSamples':int(ok.sum())})
 pic=np.uint8(im*255);pic[M]=(.80*pic[M]+.20*np.array([0,255,0])).astype('u1');tile=Image.fromarray(pic);tile.thumbnail((400,300));x=i%3*400;y=i//3*320;proof.paste(tile,(x,y));dr.text((x+3,y+302),f"training {i} conservative sky mask",fill='white')
 print(i,int(M.sum()),int(ok.sum()),flush=True)
avg=sumc/np.maximum(sumw[...,None],1e-8);bestw=np.zeros(count.shape,'f4');best=np.zeros_like(avg);countAgree=np.zeros_like(count);weighted=np.zeros_like(avg);tot=np.zeros_like(bestw)
for i in range(6):
 q,im,M=load_src(i);c,w,ok=project(q,im,M);agree=ok&(abs(c-avg).mean(-1)<.075);countAgree+=agree;w*=agree;weighted+=c*w[...,None];tot+=w;take=w>bestw;best[take]=c[take];bestw[take]=w[take]
strong=(countAgree>=2)&(tot>.025);mean=weighted/np.maximum(tot[...,None],1e-8);obs=.76*best+.24*mean;dist=distance_transform_edt(strong);alpha=np.clip(dist/38,0,1)*strong
old=cv2.resize(old,(W,H),interpolation=cv2.INTER_CUBIC);old=np.clip(old,0,1)
# Blend observed angular photographs into existing inferred environment in
# linear radiance. Outside supported upper sky the original remains.
def linear(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def srgb(a):return np.where(a<=.0031308,a*12.92,1.055*np.maximum(a,.0)**(1/2.4)-.055)
res=old.copy();res[:H//2]=srgb(linear(old[:H//2])*(1-alpha[...,None])+linear(obs)*alpha[...,None]);res=np.uint8(np.clip(res,0,1)*255+.5);Image.fromarray(res).save(out/'native-day-sky-1324.png')
M=np.zeros((H,W),'u1');M[:H//2]=np.uint8(alpha*255);Image.fromarray(M).save(out/'observed-sky-support-1324.png')
proof.save(out/'source-mask-1324-private.jpg',quality=92)
# No unsupported source color is introduced below horizon.
rep={'sources':sources,'resolution':[W,H],'twoViewSupportedSkySamples':int(strong.sum()),'featheredSkySamples':int((alpha>.05).sum()),'upperSkyFraction':float(strong.mean()),'oldSkyFile':m['environment']['overcastDaySky']['file'],'limits':'World angular direct native photo sky only where at least two training sources agree. Existing overcast dome elsewhere, cloud timing and source exposure unmeasured. Not a full hemispherical survey or exact HDR environment. Actual source reserve and translated view required.'};(out/'report-1324-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

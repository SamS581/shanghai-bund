"""Native source-supported stone/glass appearance mapped in fixed geometry coordinates.
Physical albedo estimate; no source photo emission. Mask occlusions, use only ≥2 corroborated training cameras.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-podium-support-1841';O=J/'signal-guangming-podium-material-1848';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-guangming-podium-fit-1844/podium-support-fit-public.json'));W=np.array(fit['candidateSupportXZ']);cams={q['row']:q for q in json.load(open(A/'podium-support-cameras-public.json'))['views']};train=[59,63,67,73,77,81]
polys={
59:[[(447,320),(593,330),(593,467),(545,505),(464,504),(451,365)],[(458,510),(535,512),(540,609),(464,633)]],
63:[[(438,299),(624,321),(623,446),(565,489),(449,482),(438,365)],[(447,514),(574,513),(571,636),(451,652)]],
67:[[(438,268),(552,285),(555,335),(510,374),(452,379),(438,311)]],
73:[[(464,275),(717,307),(746,394),(714,486),(578,514),(544,352)],[(563,530),(632,546),(624,709),(565,715)]],
77:[[(365,330),(540,270),(573,324),(532,385),(492,496),(390,516)],[(628,298),(726,318),(735,397),(689,421),(646,373)]],
81:[[(350,338),(514,295),(518,373),(495,488),(365,531)]]
}
im={};ms={}
for i in train:
 a=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),np.float32)/255;im[i]=a;m=Image.new('L',(a.shape[1],a.shape[0]));d=ImageDraw.Draw(m)
 for poly in polys[i]:d.polygon(poly,fill=255)
 # Exclude plant-like pixels, source mask includes only manually visible wall regions. Dark green glass may be lost conservatively.
 rr,gg,bb=a.transpose(2,0,1);green=(gg>rr+.025)&(gg>bb+.025)&(a.mean(2)<.60); from scipy.ndimage import binary_dilation
 good=(np.asarray(m)>0)&~binary_dilation(green,iterations=2);ms[i]=good
def project(row,P):
 q=cams[row];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=P-C;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1),z,C
records=[]
height=768;ymin=-5.56;ymax=23.31
bspec={1:[(1.35,5.40,10.72,20.30),(8.48,11.90,10.70,20.18),(14.20,19.28,10.70,20.28)],2:[(.75,7.20,10.73,20.72)],3:[(1.10,6.15,10.70,20.30),(9.50,15.62,11.05,20.15),(20.10,23.05,7.30,20.)]}
for i in [1,2,3]:
 a,b=W[i],W[(i+1)%6];e=b-a;length=np.linalg.norm(e);e/=length;n=np.array([e[1],-e[0]]);width=max(240,round(length/(ymax-ymin)*height));X,Y=np.meshgrid((np.arange(width)+.5)/width*length,ymax-(np.arange(height)+.5)/height*(ymax-ymin));P=np.stack([a[0]+e[0]*X,Y,a[1]+e[1]*X],-1)
 raw=[];valid=[];distance=[]
 for r in train:
  xy,z,C=project(r,P);xx,yy=xy.transpose(2,0,1);v=C-P;cos=(v[...,0]*n[0]+v[...,2]*n[1])/np.linalg.norm(v,axis=-1);mask=(z>5)&(xx>2)&(xx<im[r].shape[1]-3)&(yy>2)&(yy<im[r].shape[0]-3)&(cos>.16);mask&=map_coordinates(ms[r].astype(np.float32),(yy,xx),order=0,mode='constant',cval=0)>.5
  col=np.stack([map_coordinates(im[r][:,:,k],(yy,xx),order=1,mode='nearest')for k in range(3)],-1);raw.append(col);valid.append(mask);distance.append(cos)
 raw=np.asarray(raw);valid=np.asarray(valid);distance=np.asarray(distance);count=valid.sum(0);median=np.nanmedian(np.where(valid[...,None],raw,np.nan),axis=0);median=np.nan_to_num(median,nan=0)
 diff=np.max(abs(raw-median[None,...]),axis=-1);agree=valid&(diff<.115);strong=agree.sum(0)>=2
 # Require ≥2 supporting training sources separated by at least 8m horizontal.
 sepok=np.zeros_like(strong)
 for k,r in enumerate(train):
  for l,s in enumerate(train[k+1:],k+1):
   if np.linalg.norm(np.array(cams[r]['C'])[[0,2]]-np.array(cams[s]['C'])[[0,2]])>=8:sepok|=agree[k]&agree[l]
 support=strong&sepok
 # Mesh window geometry is explicit; don't paint window shapes onto incorrect stone positions.
 glass=np.zeros((height,width),bool)
 for x0,x1,y0,y1 in bspec[i]:glass|=(X>x0+.06)&(X<x1-.06)&(Y>y0+.06)&(Y<y1-.06)
 lum=median.mean(2);stone=support&~glass&(lum>.26)&(lum<.91)&((median.max(2)-median.min(2))<.24)
 glaze=support&glass&(lum>.055)&(lum<.65)
 # Normalize source stone relative color to existing physically shaded neutral material.
 # This preserves true fixed stone weathering, not source light intensity.
 if stone.any():base=np.median(median[stone],axis=0)
 else:base=np.array([.67,.64,.58])
 norm=np.clip(median/np.maximum(base,.10)*np.array([.69,.65,.59]),0,1)
 # Conservative alpha, smoothed on transition to prevent abrupt seams.
 def write(name,col,mask):
  alpha=gaussian_filter(binary_erosion(mask,iterations=1).astype(float),.9);alpha=np.clip(alpha,0,.96)
  rgba=np.concatenate([np.clip(col,0,1),alpha[...,None]],-1);Image.fromarray(np.uint8(np.round(rgba*255)),'RGBA').save(O/f'edge-{i}-{name}-private.png')
 write('stone',norm,stone)
 # Preserve subtle stable glazing variation; limit reflectance to modest dark green physically shaded tint.
 gc=np.clip(median*.75,[.015,.025,.018],[.35,.43,.42]);write('glass',gc,glaze)
 records.append({'edge':i,'atlasPixels':[width,height],'totalTexels':int(width*height),'multiViewSupported':int(support.sum()),'stoneSupported':int(stone.sum()),'glassSupported':int(glaze.sum()),'stoneSourceMedianRGB':base.tolist()})
 print(records[-1],flush=True)
(O/'podium-material-public.json').write_text(json.dumps({'limits':'Fixed native-source stone/glass surface estimate, no emission or copied source light. ≥2 agreeing training cameras separated ≥8m, conservative masks and stone reflectance normalization. No reserve source colors. Source image projection and pose error limit coverage.','trainingRows':train,'Yrange':[ymin,ymax],'records':records},indent=2))

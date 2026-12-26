"""Native day Raffles detail without hard projected color patches.
Separate train-derived exposure/reflectance estimates for each tower and face;
feathered non-colour texture only. Observed repeating facade bands remain
world-fixed and physically shaded. Entire source reserve excluded."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,distance_transform_edt
p=Path('quality-pilot-387/north-context-mapillary-1214/aia-raffles-day-1287');d=p/'day-atlas-1291';out=p/'relative-detail-1317';out.mkdir(exist_ok=True);J=json.load(open(d/'atlas-1291-public.json'));R=json.load(open(d/'rhythm-1292-public.json'));rows=[];groups={};proof=Image.new('RGB',(1200,390*((len(J['rows'])+3)//4)),'#333')
def stats(c):
 l=c@np.array([.2126,.7152,.0722]);p20,p75=np.percentile(l,[20,75]);return {'dark':np.median(c[l<=p20],axis=0).tolist(),'mid':np.median(c,axis=0).tolist(),'lit':np.median(c[l>=p75],axis=0).tolist()}
for i,z in enumerate(J['rows']):
 im=np.asarray(Image.open(d/z['file']).convert('RGBA'),'f4')/255;mask=im[...,3]>.5;H,W=mask.shape;c=im[...,:3];cloud=c[mask];groups.setdefault(z['tower'],[]).append(cloud[::max(1,len(cloud)//60000)])
 col=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4);den=gaussian_filter(mask.astype('f4'),[11,7]);blur=gaussian_filter(col*mask[...,None],[11,7,0])/np.maximum(den[...,None],.001);ratio=np.clip(col/np.maximum(blur,.025),.70,1.30);dist=distance_transform_edt(mask);weight=np.clip(dist/22,0,1)**1.5;weight*=mask&(den>.55)
 detail=.5*(1+.65*weight[...,None]*(ratio-1));A=np.uint8(np.clip(detail,0,1)*255+.5);fn=z['file'].replace('-rgba','-relative');Image.fromarray(A).save(out/fn);rows.append({'tower':z['tower'],'face':z['face'],'file':fn,'sourceSupportedTexels':int(mask.sum()),'featheredTexels':int((weight>.05).sum()),'perFacePaletteSRGB':stats(cloud),'maxAbsLinearModulation':float(abs(detail*2-1).max())})
 im=Image.fromarray(A);im.thumbnail((285,355));x=(i%4)*300;y=(i//4)*390;proof.paste(im,(x,y));ImageDraw.Draw(proof).text((x+3,y+360),f"{z['tower']} {z['face']} | relative detail",fill='white')
rep={'rows':rows,'palettesByTower':{k:stats(np.concatenate(v)) for k,v in groups.items()},'sourceBandRepeatCount':R['medianDetectedRepeats'],'knownStoreys':50,'sourceObservedTexels':sum(q['sourceSupportedTexels'] for q in rows),'featheredTexels':sum(q['featheredTexels'] for q in rows),'limits':'Native source contrast, not absolute albedo. Unknown faces use per-tower observed style, no pasted emission or fictitious photo fragments. Source mask edge taper avoids hard rectangles. Fixed 3D band rhythm estimated from actual training images.'};(out/'relative-1317-public.json').write_text(json.dumps(rep,indent=2));proof.save(out/'relative-1317-proof-private.jpg',quality=93);print(rep['palettesByTower'],rep['sourceObservedTexels'],rep['featheredTexels'],flush=True)

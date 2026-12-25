"""Measure distinctive curtain-wall appearance from verified licensed photos.
Use EXIF-corrected originals. Closest CC0 overcast image anchors daylight
palette, two sunny views check morphology, not a calibrated BRDF. Narrow
vertical/rectified local strips estimate horizontal rib repetition.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageOps,ImageDraw
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387/north-day-magnolia-1154');S=json.load(open(p/'sources-1154-public.json'))
# Manual strips at 700px displayed width, avoid sky, foliage, reflection sun
# and base. #8 is 2024 CC0 overcast. #4 and #6 sunny independent morphology.
regions={4:[(176,240,184,430),(164,320,214,435)],6:[(388,190,396,415),(350,290,395,430)],8:[(354,570,365,985),(277,730,337,935)],9:[(342,420,352,845),(260,590,320,780)]}
rows=[];proof=Image.new('RGB',(800,4*400),'#222');D=ImageDraw.Draw(proof)
for j,k in enumerate((8,4,6,9)):
 im=ImageOps.exif_transpose(Image.open(p/f'day-magnolia-{k:02d}.jpg')).convert('RGB');w=700;h=round(im.height*w/im.width);im=im.resize((w,h));a=np.asarray(im,'f4')/255;strip,roi=regions[k];x0,y0,x1,y1=strip;v=a[y0:y1,x0:x1];g=(v@np.array([.2126,.7152,.0722])).mean(1);hp=g-gaussian_filter1d(g,6);sc=[]
 for lag in range(4,35):
  x=hp[lag:];y=hp[:-lag];sc.append(float((x@y)/max(1e-7,np.sqrt((x@x)*(y@y)))))
 # Period varies with perspective; choose an interior local peak rather than
 # harmonics at search boundary. Source strip only; no exact floor count.
 peaks=[i for i in range(1,len(sc)-1) if sc[i]>=sc[i-1] and sc[i]>=sc[i+1]];best=max(peaks,key=lambda i:sc[i]) if peaks else int(np.argmax(sc));lag=best+4
 x0,y0,x1,y1=roi;sample=a[y0:y1,x0:x1];gray=sample@np.array([.2126,.7152,.0722]);lo=np.percentile(gray,30);hi=np.percentile(gray,72);low=sample[gray<=lo];high=sample[gray>=hi]
 rec={'sourceIndex':k,'sourceLicense':S[k-1]['license'],'samplePixels':int(gray.size),'medianRGB':np.median(sample.reshape(-1,3),0).tolist(),'darkComponentRGB':np.median(low,0).tolist(),'lightComponentRGB':np.median(high,0).tolist(),'localRibPeriodPxAt700':lag,'localPeriodCorrelation':sc[best],'limits':'Perspective-dependent local image period and dark/light samples; exposure/reflection not intrinsic glass albedo.'};rows.append(rec)
 pic=im.copy();dr=ImageDraw.Draw(pic);dr.rectangle(strip,outline='#ffae35',width=2);dr.rectangle(roi,outline='#47dbea',width=2);pic.thumbnail((310,384));proof.paste(pic,(0,j*400));crop=im.crop(roi);crop.thumbnail((270,300));proof.paste(crop,(330,j*400));D.text((610,j*400+10),f'#{k} {rec["sourceLicense"]}',fill='white');D.text((610,j*400+35),f'Local period {lag}px',fill='white');D.text((610,j*400+60),'Color samples',fill='white')
 for t,col in enumerate([rec['darkComponentRGB'],rec['medianRGB'],rec['lightComponentRGB']]):D.rectangle((610,j*400+90+t*50,755,j*400+132+t*50),fill=tuple(np.uint8(np.array(col)*255)))
proof.save(p/'morphology-1155-proof-private.jpg',quality=95)
rep={'rows':rows,'architectHeightM':319.5,'architectFloors':66,'nominalFloorPitchM':319.5/66,'overcastPaletteSource':8,'physicalMaterialHypothesis':'continuous dark desaturated blue-grey curtain wall, horizontal metallic spandrel/rib bands at each nominal floor, narrow vertical mullions, no day LED emission','limits':'Source images establish visual morphology and overcast appearance; rib physical width, mullion width, roughness, reflectance are estimated, not surveyed. Preserve verified existing 3D envelope after rejected 1136 crown shape. Actual render and independent source comparison required.'};(p/'day-morphology-1155-public.json').write_text(json.dumps(rep,indent=2));print(rep)

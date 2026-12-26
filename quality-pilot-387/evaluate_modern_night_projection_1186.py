"""Fixed independent 2014 north reference upper architecture masks.
The 2025 source is not a reserve. Different lighting dates/exposure imply
appearance MAE is a directional comparison, not exact photometric truth.
Include real translated walking-eye image of candidate without matched photo."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387');d=p/'customs-cc0-night-1165/independent-2014-actual';s=p/'customs-night-flank-909';q=json.load(open(s/'camera-944-private.json'))['north-reserve'];W,H=768,512
ref=Image.open(s/q['file']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS);files=['base','new','projected'];ims=[ref]+[Image.open(d/k/'reserve-oidn.png').convert('RGB') for k in files];arr=[np.array(im,'f4')/255 for im in ims]
# Manually outlined from existing 2014 source: no fit to candidate output.
# source coordinates 768x512
poly={
'upperClockStone':[(265,111),(298,96),(367,109),(368,186),(300,176),(266,189)],
'lantern':[(291,38),(318,29),(339,40),(340,71),(350,82),(350,94),(283,96),(284,75),(291,66)],
'upperShaft':[(253,198),(288,191),(305,190),(380,201),(378,249),(347,247),(306,247),(257,256)],
'terraceCornice':[(223,261),(255,256),(304,254),(380,259),(420,279),(442,303),(438,337),(345,331),(261,358),(158,383),(148,348),(187,322),(219,301)],
'HSBCDome':[(67,350),(80,341),(96,335),(96,327),(108,319),(109,296),(122,296),(123,322),(138,325),(138,339),(150,349),(156,368),(151,391),(73,391),(65,379)],
'front':[(304*W/1500,815*H/1000),(602*W/1500,739*H/1000),(596*W/1500,998*H/1000),(304*W/1500,998*H/1000)],
'side':[(607*W/1500,738*H/1000),(705*W/1500,750*H/1000),(705*W/1500,996*H/1000),(601*W/1500,996*H/1000)]
}
rows={};proof=Image.new('RGB',(3*W,H*2+56),'#222');dr=ImageDraw.Draw(proof)
for i,(im,label) in enumerate(zip((ims[0],ims[1],ims[3]),('Independent 2014 night photo','Earlier physical illumination','Fixed 2025 source visibility candidate'))):proof.paste(im,(i*W,0));dr.text((i*W+5,H+6),label,fill='white')
eye=Image.open(d/'projected/eye-oidn.png').convert('RGB');proof.paste(eye,(W,H+28));dr.text((W+5,2*H+34),'Translated walking-eye actual candidate (no matched photograph)',fill='white')
for k,pts in poly.items():
 mask=Image.new('L',(W,H));drm=ImageDraw.Draw(mask);drm.polygon(pts,fill=255)
 if k=='upperClockStone':
  # Dials are a separate physical geometry, not a source color target.
  drm.ellipse((265,121,299,180),fill=0);drm.ellipse((307,113,359,180),fill=0)
 M=binary_erosion(np.asarray(mask)>0,iterations=1);errs=[float(np.abs(v[M]-arr[0][M]).mean()) for v in arr[1:]]
 rows[k]={'pixels':int(M.sum()),'baseMAE':errs[0],'prior2025AtlasMAE':errs[1],'modernProjectionMAE':errs[2],'relativeImprovementVsBasePct':100*(1-errs[2]/errs[0])};mask.save(d/(k+'-1186-mask.png'))
proof.save(d/'comparison-1186-private.jpg',quality=94);rep={'regions':rows,'limits':'Independent 2014 CC0 reserve: modern 2025 lights differ in time/exposure. Region metrics are descriptive. Translated walking-eye is actual rendered candidate, not matched reference.'};(d/'evaluation-1186-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

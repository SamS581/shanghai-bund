"""Conservative per-landmark masks in calibrated source crops, then intersect
with existing architecture semantics. Hand-marked interior polygons, not
segmentation ground truth. Reserve62/70 excluded from fitting.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import distance_transform_edt
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';S=J/'signal-west-native-facade-1674';O=J/'signal-landmark-photographic-1687';O.mkdir(exist_ok=True)
# coordinates in 900x600 crops; conservative interior visible upper faces.
polys={
63:[[(500,0),(556,0),(562,95),(549,112),(501,105)],
    [(585,28),(609,3),(687,3),(688,48),(649,53),(646,208),(589,204)],
    [(653,74),(676,56),(771,57),(816,65),(815,100),(771,112),(709,143),(653,163)]],
65:[[(514,0),(567,0),(577,93),(566,108),(520,105)],
    [(604,28),(630,3),(708,3),(708,49),(670,56),(666,209),(607,201)],
    [(672,72),(694,56),(785,57),(835,65),(834,100),(780,116),(719,146),(672,162)]],
67:[[(525,0),(578,0),(585,105),(565,106),(531,86)],
    [(620,30),(652,3),(725,3),(725,49),(692,58),(687,209),(651,204),(623,105)],
    [(693,73),(709,61),(801,61),(850,68),(847,110),(805,124),(746,148),(693,162)]],
69:[[(526,0),(582,0),(587,107),(565,106),(532,86)],
    [(629,30),(658,3),(737,3),(736,51),(699,60),(695,207),(656,202),(629,111)],
    [(701,76),(717,63),(812,62),(859,70),(856,109),(810,126),(753,148),(701,164)]]
}
rows=[]
for i,ps in polys.items():
 im=Image.open(S/f'source{i}-west-architecture-alpha-private.png').convert('RGBA');arr=np.asarray(im);W,H=im.size;sem=arr[:,:,3].astype(np.float32)/255;alpha=[]
 for p in ps:
  m=Image.new('L',(W,H));ImageDraw.Draw(m).polygon([(x*2,y*2)for x,y in p],fill=255);dist=distance_transform_edt(np.asarray(m)>0);a=np.clip((dist-4)/6,0,1)*sem;alpha.append(np.uint8(a*255+.5))
 mask=np.stack(alpha,-1);Image.fromarray(mask,'RGB').save(O/f'source{i}-landmark-mask-private.png');rows.append({'camera':i,'perLandmarkMaskPixels':[int((q>127).sum())for q in alpha]})
 # nonfinal mask evidence; alpha masks in red/green/blue for three identities.
 proof=arr[:,:,:3].copy();vis=mask.max(2)>127;proof[~vis]=(proof[~vis]*.28).astype('u1');Image.fromarray(proof).resize((900,600)).save(O/f'source{i}-landmark-mask-proof-private.jpg',quality=91)
r={'trainIndices':list(polys),'reserveIndices':[62,70],'targetLandmarks':['Bund Center','Union tower','Waldorf Astoria tower'],'rows':rows,'limits':'Interior photo polygons manually marked on relevant upper surfaces. Combined with existing semantic architecture alpha, excludes nearer historic facades and objects. No raw photo or private mask published.'};(O/'landmark-mask-public.json').write_text(json.dumps(r,indent=2));print(r)

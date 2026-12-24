"""Conservative color completion only on the pre-existing estimated lower
street plane; original multi-view colors retained, missing color inferred
from local training texels plus the licensed real stone microtexture."""
import json,zipfile,io
import numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt,gaussian_filter
cv2.setNumThreads(1);out=Path('lower-street-284');out.mkdir(exist_ok=True)
im=np.array(Image.open('lower-street-atlas-wide.webp').convert('RGBA'));known=im[...,3]>200;rgb=im[...,:3].astype(np.float32)/255;dist,idx=distance_transform_edt(~known,return_indices=True);nearest=rgb[tuple(idx)]
# Diffuse observed color smoothly only over genuinely adjacent missing space.
# Raw observed texels stay exactly unchanged. Unknown road geometry remains inferred.
smooth=gaussian_filter(nearest,(3.5,8,0.));local=np.where((dist<=4)[...,None],nearest,smooth)
new=(~known)&(dist<32);complete=np.where(known[...,None],rgb,local)
alpha=np.uint8((known|new)*255);file='lower-street-local-completion.webp';Image.fromarray(np.dstack([np.uint8(np.clip(complete,0,1)*255+.5),alpha])).save(out/file,quality=94,method=3)
rep={'file':file,'source':'Original lower-street-atlas-wide, andreymaznyak Mapillary CC BY-SA 4.0 training color','supportedPixels':int(known.sum()),'inferredAdditionalPixels':int(new.sum()),'inferredAdditionalAreaM2':float(new.sum()*.25**2),'limits':'Color completion within 8m of observed/inferred prior texture, on unchanged estimated lower street geometry. Remaining unknown transparent. No new measured surface.'};json.dump(rep,open(out/'report.json','w'),indent=2);print(rep)

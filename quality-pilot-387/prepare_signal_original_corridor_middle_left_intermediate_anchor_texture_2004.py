"""Rectify a coherent native training exposure instead of mixing misregistered pixels.
The physical front geometry remains the independently triangulated roof fit. The
source selection is a training-only marked photograph, not a holdout. The existing
multiview support map is retained as evidence, not as exact texture provenance.
"""
import json,cv2,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.loads((R/'original-corridor-middle-left-intermediate-solid-prep-private.json').read_text());M=json.loads((R/'original-corridor-middle-left-intermediate-anchor-marks-private.json').read_text());C={q['row']:q for q in json.loads((R/'original-corridor-middle-left-wide-native-train-cameras-private.json').read_text())};row=M['row'];assert C[row]['part']=='train';src=cv2.imread(str(R/f'original-corridor-middle-left-wide-native-{row}-train-source-private.jpg'));W,H=256,768;out=[];review=Image.new('RGB',(460,600),'#222');draw=ImageDraw.Draw(review)
for k,q in enumerate(D):
 mark=M[q['name']];f=mark['visibleHeightFraction'];assert .65<f<.98;hh=int(H*f);p=np.array(mark['corners'],np.float32);dst=np.array([[0,0],[W-1,0],[W-1,hh-1],[0,hh-1]],np.float32);mat=cv2.getPerspectiveTransform(p,dst);patch=cv2.warpPerspective(src,mat,(W,hh),flags=cv2.INTER_CUBIC);assert np.any(patch)
 atlas=np.zeros((H,W,3),np.uint8);atlas[:hh]=patch;lower=np.median(patch[int(.85*hh):],axis=(0,1));atlas[hh:]=np.uint8(lower);q['anchorTexture']=f'original-corridor-middle-left-intermediate-{q["name"]}-rectified-anchor-atlas-private.jpg';q['anchorVisibleHeightFraction']=f;q['anchorTextureTrainingRow']=row;q['anchorTextureLimits']='Rectified one coherent marked source training front; lower base inferred with subdued constant material. Multi-view support independently prepared but pixel-level selected anchor colors are not all multi-view strict.';cv2.imwrite(str(R/q['anchorTexture']),atlas,[cv2.IMWRITE_JPEG_QUALITY,96]);im=Image.fromarray(atlas[...,::-1]);im.thumbnail((180,275));review.paste(im,(10,k*300+20));draw.text((10,k*300+4),q['name']+' rectified coherent training exposure',fill='white');out.append(q)
(R/'original-corridor-middle-left-intermediate-solid-anchor-prep-private.json').write_text(json.dumps(out,indent=2));review.save(R/'original-corridor-middle-left-intermediate-anchor-review-private.jpg',quality=94)

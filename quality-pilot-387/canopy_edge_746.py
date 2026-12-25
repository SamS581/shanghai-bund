"""Remove deterministic face-edge alpha taper from the existing source-only
canopy atlas. Zero semantic/quality samples stay zero; unsupported faces are
not filled. No holdout pixels enter the result."""
from pathlib import Path
from PIL import Image
import numpy as np,json
p=Path('quality-pilot-387/central-canopy-739');r=json.load(open(p/'bake-report-private.json'));a=np.array(Image.open(p/'canopy-native-radiance-atlas.png').convert('RGBA'));T=r['tileSize'];pad=r['padding'];step=T+2*pad;H,W=a.shape[:2];col=r['cols'];row=H//step
v=np.arange(T);edge=np.minimum.reduce([np.tile(v,(T,1)),np.tile(v[::-1],(T,1)),np.tile(v[:,None],(1,T)),np.tile(v[::-1,None],(1,T))]);edge=np.clip((edge+.3)/1.6,0,1);edge=np.pad(edge,((pad,pad),(pad,pad)),mode='edge')
alpha=a[:,:,3].reshape(row,step,col,step).transpose(0,2,1,3);before=alpha.copy();alpha[:]=np.uint8(np.clip(np.round(alpha/edge[None,None]),0,255));assert np.array_equal(before>0,alpha>0)
Image.fromarray(a).save(p/'canopy-native-radiance-no-grid-746.png')
rep={'adjustedAlphaPixels':int((alpha!=before).sum()),'preservedNonzeroSupport':int((alpha>0).sum()),'limits':'Reverses independent face edge taper, leaves original semantic/quality and unsupported zeros unchanged; no new photo colors or geometry.'};(p/'edge-746-public.json').write_text(json.dumps(rep,indent=2));print(rep)

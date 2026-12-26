"""Retain older corroborated atlas where it disagrees with new color.
No overlap with separately measured local grade; the renderer restricts
application to the previous 1637 triangle set only.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-plaza-native-1685';N=J/'signal-plaza-conservative-1686';N.mkdir(exist_ok=True)
new=np.asarray(Image.open(O/'plaza-native-rgba-private.png').convert('RGBA'),np.float32)/255;H,W=new.shape[:2];old=np.asarray(Image.open(J/'signal-plaza-paving-bands-candidate/plaza-observed-dusk-private.png').convert('RGBA').resize((W,H),Image.Resampling.BILINEAR),np.float32)/255
diff=np.abs(old[:,:,:3]-new[:,:,:3]).mean(2);oldSupport=old[:,:,3]
# Strong prior samples protected unless RGB agrees. Gradual transition.
conflict=np.clip((diff-.05)/.08,0,1)*np.clip(oldSupport*1.5,0,1);new[:,:,3]*=(1-conflict)
Image.fromarray(np.uint8(np.clip(new,0,1)*255+.5),'RGBA').save(N/'plaza-native-rgba-private.png')
r=json.load(open(O/'plaza-native-public.json'));b=np.array(r['boundsST']);a=np.prod(b[1]-b[0])/(W*H);r['newStrongAlphaAreaAfterPriorProtectionM2']=float((new[:,:,3]>.5).sum()*a);r['guardedOldAreaM2']=float((conflict>.25).sum()*a);r['limits']+=' Prior source atlas protected from conflicting replacement. Exact 1637 target mesh only, separate measured grade unmodified.';(N/'plaza-native-public.json').write_text(json.dumps(r,indent=2));print(r['newStrongAlphaAreaAfterPriorProtectionM2'],r['guardedOldAreaM2'])

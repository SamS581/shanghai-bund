import bpy,numpy as np
from pathlib import Path
for p in Path('quality-pilot-387/route-crowd-993-actual').glob('*/crowd-id-0001.exr'):
 im=bpy.data.images.load(str(p),check_existing=False);w,h=im.size;a=np.empty(w*h*4,'f4');im.pixels.foreach_get(a);v=a.reshape(h,w,4)[::-1,:,0];np.save(p.with_name('crowd-id-exact.npy'),v);print(p,np.unique(v,return_counts=True),flush=True)

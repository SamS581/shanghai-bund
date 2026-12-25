import bpy,numpy as np
from pathlib import Path
for p in Path('quality-pilot-387/west-night-window-prior-974-actual').glob('*/mat-isolate-0001.exr'):
 im=bpy.data.images.load(str(p),check_existing=False);w,h=im.size;a=np.array(im.pixels[:],dtype='f4').reshape(h,w,4)[::-1]
 print(p,w,h,np.unique(a[...,0],return_counts=True),flush=True)
 np.save(p.with_name('mat-isolate-exact.npy'),a[...,0])

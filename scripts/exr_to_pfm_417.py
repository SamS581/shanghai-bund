"""Use Blender's native EXR decoder to export linear PFM for CPU OIDN."""
import bpy,numpy as np,sys
from pathlib import Path
folder=Path(sys.argv[sys.argv.index('--')+1])
for key in ['beauty','normal','albedo']:
 f=next(folder.glob(key+'-*.exr'));im=bpy.data.images.load(str(f));w,h=im.size;v=np.empty(w*h*4,'f4');im.pixels.foreach_get(v);rgb=v.reshape(h,w,4)[...,:3].astype('<f4')
 with open(folder/(key+'.pfm'),'wb') as out:out.write(f'PF\n{w} {h}\n-1.0\n'.encode());out.write(np.ascontiguousarray(rgb).tobytes())

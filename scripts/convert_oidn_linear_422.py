"""Color-manage actual CPU-denoised linear radiance through the original
Blender scene's display transform. Verify raw pass reconstruction against
original render separately. No generated or inpainted color."""
import bpy,numpy as np,sys
from pathlib import Path
p=Path(sys.argv[sys.argv.index('--')+1]);s=bpy.context.scene
print('view',s.view_settings.view_transform,s.view_settings.look,s.view_settings.exposure,s.view_settings.gamma,flush=True)
def read_pfm(f):
 with open(f,'rb') as file:
  assert file.readline().strip()==b'PF';w,h=map(int,file.readline().split());scale=float(file.readline());a=np.frombuffer(file.read(),dtype='<f4' if scale<0 else '>f4').reshape(h,w,3)
 return a
for key in ['beauty','denoised']:
 a=read_pfm(p/(key+'.pfm'));h,w=a.shape[:2];assert np.isfinite(a).all();rgba=np.dstack([a,np.ones((h,w),np.float32)]).astype('f4')
 im=bpy.data.images.new('actual linear '+key,width=w,height=h,alpha=True,float_buffer=True);im.colorspace_settings.name='Linear Rec.709';im.pixels.foreach_set(rgba.ravel());im.save_render(str(p/(key+'-display.png')),scene=s)
 print(key,a.shape,float(a.min()),float(a.max()),flush=True)

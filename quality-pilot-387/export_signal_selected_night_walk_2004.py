"""Export filtered linear radiance using the actual selected scene's color
management, without a new render or arbitrary postcolor changes."""
import bpy,numpy as np,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';tag=sys.argv[-1];q=np.load(R/f'night-guide-denoised-{tag}-radiance-private.npz')['radiance'];h,w=q.shape[:2];im=bpy.data.images.new('Guide filtered physical linear render',width=w,height=h,alpha=True,float_buffer=True);arr=np.concatenate([q[::-1],np.ones((h,w,1),np.float32)],axis=-1).astype(np.float32);im.pixels.foreach_set(arr.ravel());im.update();bpy.context.scene.render.image_settings.file_format='PNG';bpy.context.scene.render.image_settings.color_mode='RGB';im.save_render(str(R/f'night-guide-denoised-{tag}-proof-private.png'),scene=bpy.context.scene)

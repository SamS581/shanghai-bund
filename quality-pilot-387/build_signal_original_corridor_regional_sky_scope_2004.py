"""Conservative alternate local skyline visibility test. Save original meshes
and visibility before sixth-region-only source corrections, then restore the
original outside the independently validated source region. No base file
save, no relocation, no claim of seamless real-time transition. Actual near
and far walking comparisons required before selecting this policy.
"""
import bpy
MUTABLE=('1651 mapped city proxy context','2004 north independently supported photographic surfaces','landmark 177931019 part 3','1965 selected green upper landmark physical planes')
LOCAL_PREFIXES=('2004 sixth bounded forward source depth grid candidate','2004 sixth bounded Pudong source depth grid candidate','2004 fixed source tower ','2004 sixth scenic far skyline supported ribbons')
def snapshot():
 return {n:(bpy.data.objects[n].data,bpy.data.objects[n].hide_render)for n in MUTABLE if n in bpy.data.objects}
def apply(original,current,local,first=False,middle=False):
 for n,(data,hidden) in (current if local else original).items():
  ob=bpy.data.objects.get(n)
  if ob is not None:ob.data=data;ob.hide_render=hidden
 visible=0
 for ob in bpy.context.scene.objects:
  if ob.name.startswith(LOCAL_PREFIXES):ob.hide_render=not local;visible+=1
 firstCount=0
 for ob in bpy.context.scene.objects:
  if ob.name.startswith('2004 first bounded Pudong source depth grid candidate'):ob.hide_render=not first;firstCount+=1
 middleCount=0
 for ob in bpy.context.scene.objects:
  if ob.name.startswith('2004 middle bounded Pudong source depth grid candidate'):ob.hide_render=not middle;middleCount+=1
 bpy.context.view_layer.update();return dict(middleLocalSkylineActive=bool(middle),middleOverlayObjects=middleCount,firstLocalSkylineActive=bool(first),firstOverlayObjects=firstCount,sixthLocalSkylineActive=bool(local),affectedLegacyObjects=len(original),localOverlayObjects=visible,limits='Camera region diagnostic; Sixth and first overlays are locally scoped; optional middle source grid limited to its training camera path interval. Seamless live transition not yet verified.')

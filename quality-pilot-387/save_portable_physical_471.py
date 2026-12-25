"""Freeze loaded physical scene into a portable private Blender checkpoint.
Pack image data, preserve all mode materials, do not publish owner derivatives."""
import bpy,json,sys,os,time
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';a=sys.argv[sys.argv.index('--')+1:];target=Path(a[0]);missing=[];external=[]
for im in bpy.data.images:
 if im.source!='FILE' or im.packed_file:continue
 f=Path(bpy.path.abspath(im.filepath))
 if not f.is_file():missing.append({'image':im.name,'source':str(f)})
 else:external.append({'image':im.name,'bytes':f.stat().st_size})
# Every external asset must actually exist. Old unused images may safely remain
# only if no users; otherwise fail and list missing.
if missing:
 print('missing',missing,flush=True);raise RuntimeError('Missing image(s) before pack')
bpy.ops.file.pack_all();rem=[im.name for im in bpy.data.images if im.source=='FILE' and not im.packed_file];assert not rem,rem
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(target),compress=True)
rep={'packedImages':sum(bool(im.packed_file) for im in bpy.data.images),'externalImagesPacked':len(external),'sourceFileBytes':sum(q['bytes'] for q in external),'compressedBlendBytes':target.stat().st_size,'missingImages':0,'limits':'Private owner-authorized source derivatives packed; never publish to GitHub.'}
(target.with_suffix('.json')).write_text(json.dumps(rep,indent=2));print(rep,flush=True)

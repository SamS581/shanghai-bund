"""Pack external CP959 textures from the private rapid runtime archive."""
import bpy
import sys
import zipfile
from pathlib import Path


def pack(archive):
    images=[i for i in bpy.data.images if i.source=='FILE' and not i.packed_file]
    count=0
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        for image in images:
            key=image.filepath.removeprefix('//')
            if key not in names:
                print('unresolved',image.name,key,flush=True)
                continue
            data=z.read(key)
            image.pack(data=data,data_len=len(data))
            assert image.packed_file and image.packed_file.size==len(data)
            count+=1
    print('packed runtime images',count,'of',len(images),flush=True)
    if count!=len(images):
        raise RuntimeError('Unresolved image dependencies')


if __name__=='__main__':
    archive,out=[Path(p).resolve() for p in sys.argv[sys.argv.index('--')+1:]]
    s=bpy.context.scene
    assert s.get('east_study_revision')==1413
    if out.exists() or out.suffix!='.blend':
        raise ValueError('Use a new private .blend path')
    pack(archive)
    s['east_study_revision']=1414
    result=bpy.ops.wm.save_as_mainfile(filepath=str(out),copy=True,compress=True)
    assert 'FINISHED' in result

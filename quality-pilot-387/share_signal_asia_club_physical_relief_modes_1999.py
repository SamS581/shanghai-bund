"""Append exact qualified shallow architectural mesh into day and night.
Warp the corresponding existing sharp period texture identically, preserve
the rest of each scene. No new camera or material beyond the shared wall."""
from pathlib import Path
import bpy,sys
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night');s=bpy.context.scene;name='1999 source-aligned central facade physical relief';matname='1651 178410323 wall2 observed dusk atlas';m=bpy.data.materials[matname]
n=next(x for x in m.node_tree.nodes if x.type=='TEX_IMAGE' and x.image);im=bpy.data.images.load(str(R/f'asia-club-wall0-relief-{mode}-compact-warped-private.png'),check_existing=False);im.pack();n.image=im
with bpy.data.libraries.load(str(R/'signal-dusk-asia-club-physical-relief-1999-trial.blend'),link=False)as(src,dst):
 assert name in src.objects;dst.objects=[name]
o=dst.objects[0];s.collection.objects.link(o);o.data.materials[0]=m
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-asia-club-physical-relief-1999-trial.blend'))

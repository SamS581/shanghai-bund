"""Integrated northern physical scene candidate, not a selected release.

Compose actual individually validated dusk geometry/visibility, mapped visual
endpoint continuation, and park/monument. Compare a single combined scene
at walking-height across modes. Alternative atlas, crown, and all-mode
geometry/material flags are explicit experiments; do not silently select them.
No changed walking envelope, no private assets in public repository.
"""
import os,json,bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
variant=os.environ.get('BUND_NORTH_INTEGRATE_VARIANT','jointvis')
assert variant in ('base','jointvis','jointnative','jointatlas','jointdense','jointdensegate')
alt=os.environ.get('BUND_NORTH_INTEGRATE_ALTMODE')=='1'
mode_tex=os.environ.get('BUND_NORTH_INTEGRATE_MODE_TEXTURE')=='1'
park_shared=os.environ.get('BUND_PARK_SHARED_MODES')=='1'
crown=os.environ.get('BUND_NORTH_INTEGRATE_CROWN')=='1'
assert not mode_tex or alt, '1112 mode texture needs the corresponding corrected all-mode geometry'
assert not crown or variant=='jointvis', 'Separate atlas overlays may conflict with crown-truncated original face'
applied=[]
def run(name):
    print('1123 applying',name,flush=True);ns={'__name__':'__main__'}
    exec(compile((p/name).read_text(),name,'exec'),ns);applied.append(name);return ns
run('compose_physical_quality_1051.py')
if variant!='base':
    run('apply_endpoint_visual_surface_1053.py')
    run('apply_north_memorial_1080.py')
    run('apply_north_park_context_1097.py')
    run('apply_joint_north_bank_1093.py')
    run('apply_north_semantic_source_1099.py')
    run('apply_joint_rebuilt_visibility_1103.py')
    if variant!='jointvis':
        run('apply_joint_native_projector_1102.py')
        if variant=='jointatlas':run('apply_joint_facade_atlas_1106.py')
        if variant=='jointdense':run('apply_dense_north_facade_1119.py')
        if variant=='jointdensegate':run('apply_dense_north_facade_1122.py')
    if alt:run('apply_joint_altmode_1109.py')
    if mode_tex:run('apply_joint_mode_transfer_1112.py')
    if crown:run('apply_parametric_north_arch_1057.py')
    if park_shared:
        # Physically shaded static terrain/vegetation, no dusk photo textures.
        # This is an explicit continuity experiment, not an assertion that
        # the unknown source daytime or nighttime colors have been measured.
        park=[o for o in bpy.data.objects if o.name.startswith('1097 ')]
        prev=bpy.app.driver_namespace['apply_selected_923']
        def mode(m):
            prev(m)
            for o in park:o.hide_render=False
        bpy.app.driver_namespace['apply_selected_923']=mode
else:
    park_shared=alt=mode_tex=crown=False
(p/f'composition-1123-{variant}-public.json').write_text(json.dumps({
    'candidate':variant,'applied':applied,'allModeGeometry':alt,
    'dayNightPhysicalMaterialTransfer':mode_tex,'parkSharedModes':park_shared,
    'duskCrown':crown,'limits':'Integrated candidate, exterior mapped context visual only. No new navigation or new release. Actual translated day/dusk/night and lateral walking comparisons required.'},indent=2))
print('1123 integrated',variant,alt,mode_tex,park_shared,crown,flush=True)

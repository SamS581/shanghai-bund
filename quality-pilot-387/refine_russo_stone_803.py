"""Geometry-first Russo lower facade candidate. Decorative lower courses
and side reveals are inferred from the permitted historic architectural
references, not stereo measurements; no heldout image is used.
Execute after apply_russo_body_796.py in the same Blender Python namespace.
"""
assert 'P' in globals() and 'W' in globals()
# Physically shaded stone block pattern in world coordinates, not extrusion of
# source pixels. Only the physical fallback changes, observed photo layers stay.
for ma in (stone,side,column,trim):
    nt=ma.node_tree;n=nt.nodes;l=nt.links;bs=n.get('Principled BSDF')
    geo=n.new('ShaderNodeNewGeometry')
    sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb
    a=n.new('ShaderNodeVectorMath');a.operation='DOT_PRODUCT';a.inputs[1].default_value=nb;l.new(sub.outputs[0],a.inputs[0])
    depth=n.new('ShaderNodeVectorMath');depth.operation='DOT_PRODUCT';depth.inputs[1].default_value=eb;l.new(sub.outputs[0],depth.inputs[0])
    xyz=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],xyz.inputs[0])
    uv=n.new('ShaderNodeCombineXYZ');l.new(a.outputs['Value'] if ma!=side else depth.outputs['Value'],uv.inputs[0]);l.new(xyz.outputs['Z'],uv.inputs[1])
    brick=n.new('ShaderNodeTexBrick');brick.offset=.5;brick.offset_frequency=2;brick.squash=1.;brick.inputs['Scale'].default_value=1.;brick.inputs['Mortar Size'].default_value=.013;brick.inputs['Mortar Smooth'].default_value=.018
    brick.inputs['Brick Width'].default_value=1.55;brick.inputs['Row Height'].default_value=.52
    brick.inputs['Color1'].default_value=(.30,.235,.185,1);brick.inputs['Color2'].default_value=(.40,.33,.27,1);brick.inputs['Mortar'].default_value=(.17,.135,.11,1)
    l.new(uv.outputs[0],brick.inputs['Vector'])
    # Courses only on the wall, not individual sculptural trim.
    if ma in (stone,side):
        l.new(brick.outputs['Color'],bs.inputs['Base Color'])
        bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.38;bump.inputs['Distance'].default_value=.032;bump.invert=True;l.new(brick.outputs['Fac'],bump.inputs['Height'])
        if bs.inputs['Normal'].is_linked:l.new(bs.inputs['Normal'].links[0].from_socket,bump.inputs['Normal'])
        l.new(bump.outputs['Normal'],bs.inputs['Normal'])
    else:
        bs.inputs['Base Color'].default_value=(.36,.29,.245,1)
# Base plinth and continuous horizontal entablature between floors, broken at
# the openings rather than a painted stripe across windows.
P.clear();F.clear()
for k,yy,h,dep in [('low skirting',-3.33,.26,.20),('lower plinth cap',-2.76,.17,.26),('story string course',3.37,.16,.30),('story upper molding',3.57,.14,.22)]:
    cuts=[n0,n1]
    for a,b,lo,hi,arch,div in lower:
        if lo<yy+h and hi>yy:cuts.extend([a,b])
    cuts=sorted(set(cuts))
    for a,b in zip(cuts[:-1],cuts[1:]):
        if any(x<(a+b)/2<z and lo<yy+h and hi>yy for x,z,lo,hi,arch,div in lower):continue
        box(k,column,0,dep,a,b,yy,yy+h)
# Deeper raised stone-surround jambs with recessed lower glazing framed into
# cells, with a darkened central doorway rather than five identical blanks.
for i,(a,b,lo,hi,arch,div) in enumerate(lower):
    cy=hi-(b-a)/2 if arch else hi
    for x in (a,b):
        box('raised lower jamb band',column,.02,.24,x-.14,x+.14,lo,cy)
        box('lower jamb base block',column,.02,.31,x-.19,x+.19,lo,lo+.25)
    if arch:
        r=(b-a)/2;center=(a+b)/2
        for th0,th1 in zip(np.linspace(0,np.pi,17)[:-1],np.linspace(0,np.pi,17)[1:]):
            ar=np.array([[center-r*np.cos(th),cy+r*np.sin(th)] for th in (th0,th1)])
            ex=np.array([[center-(r+.23)*np.cos(th),cy+(r+.23)*np.sin(th)] for th in (th0,th1)])
            poly('segmented stone voussoir',column,[W(.255,*ar[0]),W(.255,*ar[1]),W(.255,*ex[1]),W(.255,*ex[0])])
            # Radial masonry seam in the shallow relief.
            poly('arch radial masonry seam',frame,[W(.258,*ar[0]),W(.258,*ex[0]),W(.258,ex[0,0]+.018,ex[0,1]+.012),W(.258,ar[0,0]+.018,ar[0,1]+.012)])
        box('projecting arch keystone',column,.05,.34,center-.13,center+.13,hi-.02,hi+.27)
    for y in (lo+.9,lo+1.85,lo+2.8):
        if y<cy-.2:wall('lower glazing narrow bars',frame,a,b,y-.035,y+.035,-.335)
# The left and right plain returns inherit the same light-absorbing stone
# courses; add only continuous molding where visible. Length is the inferred
# original five metre connection, not a new mapped building footprint.
for x in (n0,n1):
    for y,h in [(-2.76,.16),(3.37,.24),(10.95,.18),(corn,.28)]:
        box('side return cast stone band',column,-5,.06,x-.09,x+.09,y,y+h)
for (name,mn),v in P.items():
    me=bpy.data.meshes.new('803 '+name);me.from_pydata(v,[],F[(name,mn)]);me.update()
    o=bpy.data.objects.new('landmark 178405875 part 803 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials[mn]);o.pass_index=7961
print('803 additional faces',sum(map(len,F.values())),flush=True)

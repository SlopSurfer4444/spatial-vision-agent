"""Blender background test. Creates a new scene. Run with --factory-startup --python ... -- DIR."""
import bpy, sys, json
from pathlib import Path
import numpy as np
from mathutils import Vector
out=Path(sys.argv[sys.argv.index('--')+1]).resolve()
out.mkdir(parents=True,exist_ok=False)
s=bpy.data.scenes.new('Depth ambiguity')
bpy.context.window.scene=s
s.render.engine='CYCLES'
s.cycles.device='CPU'
s.cycles.samples=4
s.cycles.use_denoising=False
s.cycles.use_animated_seed=False
s.cycles.seed=42
s.render.resolution_x=400
s.render.resolution_y=160
s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG'
cam=bpy.data.cameras.new('Ortho')
cam.type='ORTHO'
cam.ortho_scale=.400
s.camera=bpy.data.objects.new('Test',cam)
s.collection.objects.link(s.camera)
s.camera.location=(0,0,1)
def strip(name,x0,x1,brightness):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata([(x0,-.12,0),(x1,-.12,0),(x1,.12,0),(x0,.12,0)],[],[(0,1,2,3)])
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    nodes=m.node_tree.nodes
    n=nodes.new('ShaderNodeEmission')
    n.inputs[0].default_value=(brightness,brightness,brightness,1)
    m.node_tree.links.new(n.outputs[0],next(i for i in nodes if i.type=='OUTPUT_MATERIAL').inputs[0])
    mesh.materials.append(m)
    obj=bpy.data.objects.new(name,mesh)
    s.collection.objects.link(obj)
    return obj
strip('Left',-.25,-.002,.45)
strip('Right',.002,.25,.45)
base=strip('Black',-.002,.002,.006)
stats={}
images=[]
for n,z in [('flush',0.),('recess',-.012)]:
    base.location.z=z
    bpy.context.view_layer.update()
    dg=bpy.context.evaluated_depsgraph_get()
    def hit(x):
        ok,p,*_=s.ray_cast(dg,Vector((x,0,1)),Vector((0,0,-1)))
        assert ok
        return float(p.z)
    stats[n+'_mm']=1000*(hit(.008)-hit(0))
    path=str(out/(n+'.png'))
    s.render.filepath=path
    bpy.ops.render.render(write_still=True,scene=s.name)
    im=bpy.data.images.load(path,check_existing=False)
    images.append(np.array(im.pixels[:]).reshape(160,400,4))
    bpy.data.images.remove(im)
stats['max_delta']=float(np.abs(images[0]-images[1]).max())
stats['contrast']=float(images[0][80,190,0]-images[0][80,200,0])
print(stats)
assert abs(stats['recess_mm']-12)<.001 and abs(stats['flush_mm'])<.001 and stats['contrast']>.1
assert stats['max_delta']<.0001
(out/'proof.json').write_text(json.dumps(stats,indent=2))

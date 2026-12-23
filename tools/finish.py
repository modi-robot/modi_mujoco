"""White shells with black caps using per-face UVs on the original triangles."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

BOUNDS=json.loads(Path(__file__).with_name('motor_caps.json').read_text())


def write_textured_mesh(stl, bounds):
    # Export in original order and float32 precision for exactly the same hull.
    z,r=bounds
    faces=np.frombuffer(stl.read_bytes(),offset=84,
        dtype=[('n','<f4',3),('v','<f4',(3,3)),('pad','<u2')])['v']
    p=faces.astype(np.float64)*1000
    cap=((np.abs(p[:,:,2])>=z-.05)&(np.linalg.norm(p[:,:,:2],axis=-1)<=r+.05)).all(1)
    target=stl.with_suffix('.obj')
    vertices={}
    indices=[]
    with target.open('w') as f:
        for triangle in faces:
            tri=[]
            for xyz in triangle:
                v=tuple(xyz)
                if v not in vertices:
                    vertices[v]=len(vertices)+1
                    f.write('v %.9g %.9g %.9g\n'%v)
                tri.append(vertices[v])
            indices.append(tri)
        # Each face samples one texel region. No stripe crosses a triangle.
        f.write('vt 0.25 0.25\nvt 0.75 0.25\n')
        for black,tri in zip(cap,indices):
            t=2 if black else 1
            f.write('f '+' '.join(f'{j}/{t}' for j in tri)+'\n')
    if not cap.any() or cap.all():
        raise ValueError(f'Check cap limits for {stl}')
    return target


def paint(model,assets):
    section=model.find('asset')
    for m in section.findall('material') + section.findall("texture[@name='cap_finish']"):
        section.remove(m)
    ET.SubElement(section,'texture',name='cap_finish',type='2d',builtin='checker',
                  rgb2='.90 .90 .90',rgb1='.05 .05 .05',width='32',height='32')
    ET.SubElement(section,'material',name='arm_white',rgba='.90 .90 .90 1',specular='.22',shininess='.52')
    ET.SubElement(section,'material',name='arm_caps',texture='cap_finish',rgba='1 1 1 1',specular='.13',shininess='.42')
    for geom in model.findall('.//geom[@mesh]'):
        name=geom.get('mesh')
        color='arm_white'
        if name[1:6]=='_Link' and name[6:] in BOUNDS:
            mesh=section.find(f"mesh[@name='{name}']")
            stl=assets/'meshes'/(name+'.STL')
            obj=write_textured_mesh(stl,BOUNDS[name[6:]])
            mesh.set('file','meshes/'+obj.name)
            color='arm_caps'
        geom.set('material',color)


if __name__=='__main__':
    assets=Path(__file__).resolve().parents[1]/'assets'
    file=assets/'robot.xml'
    tree=ET.parse(file,parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    paint(tree.getroot(),assets)
    ET.indent(tree)
    tree.write(file,encoding='unicode')

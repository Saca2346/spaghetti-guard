import vtk, cadquery as cq, sys
from assy import *
from spaghettiguard_cad import *
def actor(w,col,op=1):
    r=vtk.vtkPolyDataMapper(); pd=w.toVtkPolyData(0.03,0.1,True) if hasattr(w,"toVtkPolyData") else cq.Compound.makeCompound(w.vals()).toVtkPolyData(0.03,0.1,True)
    n=vtk.vtkPolyDataNormals(); n.SetInputData(pd); n.SetFeatureAngle(30); n.Update(); r.SetInputConnection(n.GetOutputPort()); r.ScalarVisibilityOff()
    a=vtk.vtkActor(); a.SetMapper(r); p=a.GetProperty(); p.SetColor(*col); p.SetOpacity(op); p.SetAmbient(.42); p.SetDiffuse(.85); p.SetSpecular(.12)
    e=vtk.vtkFeatureEdges(); e.SetInputConnection(n.GetOutputPort()); e.SetFeatureAngle(28); e.BoundaryEdgesOff(); e.NonManifoldEdgesOff(); e.ManifoldEdgesOff()
    m=vtk.vtkPolyDataMapper(); m.SetInputConnection(e.GetOutputPort()); m.ScalarVisibilityOff(); g=vtk.vtkActor(); g.SetMapper(m); g.GetProperty().SetColor(.12,.12,.12); g.GetProperty().SetLineWidth(1.6)
    return a,g
def shot(items,fn,az=-35,el=28,size=(1800,1300),zoom=1.25):
    R=vtk.vtkRenderer(); R.SetBackground(1,1,1)
    for w,c in items:
        for a in actor(w,c): R.AddActor(a)
    W=vtk.vtkRenderWindow(); W.SetOffScreenRendering(1); W.SetMultiSamples(8); W.SetSize(*size); W.AddRenderer(R)
    c=R.GetActiveCamera(); c.SetPosition(0,-1,0); c.SetFocalPoint(0,0,0); c.SetViewUp(0,0,1); c.Azimuth(az); c.Elevation(el); c.ParallelProjectionOn(); R.ResetCamera(); c.Zoom(zoom); R.ResetCameraClippingRange()
    l=vtk.vtkLight(); l.SetLightTypeToCameraLight(); l.SetPosition(.6,1,1); l.SetIntensity(.5); R.AddLight(l)
    W.Render(); f=vtk.vtkWindowToImageFilter(); f.SetInput(W); f.ReadFrontBufferOff(); f.Update(); p=vtk.vtkPNGWriter(); p.SetFileName(fn); p.SetInputConnection(f.GetOutputPort()); p.Write()
import assy; P=assy.P
OR=(.85,.33,.10); GR=(.25,.27,.30); PC=(.10,.42,.22); LG=(.82,.82,.80); BL=(.15,.30,.55)
if __name__=="__main__":
    up=lambda w,z: w.translate((0,0,z))
    inside=[(up(P["pcb"],0),PC),(P["opi"],BL),(P["buck"],(.55,.2,.2)),(P["relay"],(.2,.2,.22)),(P["tray"],LG)]
    shot([(P["base"],GR)]+inside,"out/r_terbuka.png")
    shot([(P["base"],GR),(up(P["lid"],95),OR),(up(P["pcb"],38),PC),(up(P["tray"],22),LG),(up(P["opi"],38),BL),(P["buck"],(.55,.2,.2)),(P["relay"],(.2,.2,.22))],"out/r_urai.png",zoom=1.2)
    shot([(P["base"],GR),(P["lid"],OR)]+inside,"out/r_tertutup.png",az=-32,el=30)
    A=cam_arm(); H=cam_head().rotate((0,0,24),(0,1,24),25).translate((12+6+4,0,110-24))
    shot([(A,GR),(H,OR)],"out/r_kamera.png",size=(1000,1300),az=-55,el=18,zoom=1.1)
    shot([(estop(),OR)],"out/r_estop.png",size=(1000,900),zoom=1.1)

"""Gambar kerja A3, proyeksi Eropa (sudut pertama, ISO 5456-2), dari model 3D dengan hidden-line removal."""
import cadquery as cq, ezdxf, math, sys
from ezdxf.enums import TextEntityAlignment as TA
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCP.BRepLib import BRepLib
import spaghettiguard_cad as c
from spaghettiguard_cad import *
VIEW={"F":((0,-1,0),(1,0,0)),"T":((0,0,1),(1,0,0)),"L":((-1,0,0),(0,-1,0)),"I":((-.62,-.68,.5),None)}
def hlr(shape,v):
    n,x=VIEW[v]
    if x is None:
        l=math.hypot(n[0],n[1]); x=(-n[1]/l,n[0]/l,0)
    A=HLRBRep_Algo(); A.Add(shape.wrapped); A.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0,0,0),gp_Dir(*n),gp_Dir(*x)))); A.Update(); A.Hide(); S=HLRBRep_HLRToShape(A)
    def seg(names):
        out=[]
        for m in names:
            s=getattr(S,m)()
            if s is None or s.IsNull(): continue
            BRepLib.BuildCurves3d_s(s)
            for e in cq.Shape(s).Edges() if hasattr(cq.Shape(s),"Edges") else []:
                k=1 if e.geomType()=="LINE" else max(6,min(40,int(e.Length()/0.8)))
                p=[e.positionAt(i/k) for i in range(k+1)]; out.append([(q.x,q.y) for q in p])
        return out
    return seg(["VCompound","OutLineVCompound","Rg1LineVCompound"] if v!="I" else ["VCompound","OutLineVCompound"]), ([] if v=="I" else seg(["HCompound","OutLineHCompound"]))
def flat(v,p):   # titik 3D -> 2D pandangan
    x,y,z=p; return {"F":(x,z),"T":(x,y),"L":(-y,z)}[v]
class Sheet:
    def __init__(s,title,no,scale,mat="PETG",qty=1,total=7,note=(),sktext=None):
        s.d=ezdxf.new("R2010",setup=True); s.m=s.d.modelspace(); s.k=scale; s.no=no
        for n,col,lw,lt in(("GARIS",7,50,"CONTINUOUS"),("TERSEMBUNYI",8,25,"DASHED"),("SUMBU",1,18,"CENTER"),("UKURAN",5,18,"CONTINUOUS"),("TEKS",7,25,"CONTINUOUS"),("BINGKAI",7,50,"CONTINUOUS")):
            s.d.layers.add(n,color=col,lineweight=lw,linetype=lt)
        s.d.header["$LTSCALE"]=1
        st=s.d.styles.new("T",dxfattribs={"font":"DejaVuSans.ttf"})
        ds=s.d.dimstyles.new("SG",dxfattribs={"dimtxt":2.8,"dimasz":2.6,"dimexe":1.2,"dimexo":1.0,"dimgap":.8,"dimtad":1,"dimlfac":1/scale,"dimdec":1,"dimdsep":ord(","),"dimzin":8,"dimclrd":5,"dimclre":5,"dimclrt":5,"dimtxsty":"T","dimtih":0,"dimtoh":0})
        L=lambda pts,lay="BINGKAI": s.m.add_lwpolyline(pts,dxfattribs={"layer":lay},close=True)
        L([(20,10),(410,10),(410,287),(20,287)])
        x0,y0=240,10; L([(x0,y0),(410,y0),(410,y0+42),(x0,y0+42)])
        for y in(24,38): s.m.add_line((x0,y),(410,y),dxfattribs={"layer":"BINGKAI"})
        for x,a,b in((300,10,38),(345,10,38),(378,10,38)): s.m.add_line((x,a),(x,b),dxfattribs={"layer":"BINGKAI"})
        t=s.txt; t(title,x0+3,41.5,5); t("SPAGHETTI GUARD - ENDER 3 PRO",x0+3,48.6-.2,2.2)
        for lab,val,x,y in(("Digambar","S. S. Wardana",x0,24),("Bahan",mat,300,24),("Skala",sktext or ("%g:1"%scale if scale>=1 else "1:%g"%(1/scale)).replace(".",","),345,24),("Ukuran","A3",378,24),("Institusi","D4 TRSE, Universitas Negeri Malang",x0,10),("Jumlah",str(qty),300,10),("Tanggal","2026-12-25",345,10),("Lembar",f"{no}/{total}",378,10)):
            t(lab,x+2,y+10.6,1.7); t(val,x+2,y+4,2.6 if len(val)<20 else 2.05)
        # simbol proyeksi sudut pertama
        cx,cy=388,45; s.m.add_lwpolyline([(cx-6,cy-3),(cx+2,cy-1.6),(cx+2,cy+1.6),(cx-6,cy+3)],close=True,dxfattribs={"layer":"TEKS"})
        for r in(1.6,3): s.m.add_circle((cx+10,cy),r,dxfattribs={"layer":"TEKS"})
        s.m.add_line((cx-8,cy),(cx+15,cy),dxfattribs={"layer":"SUMBU"})
        for i,n in enumerate(("Satuan mm. Toleransi umum ISO 2768-m.",)+tuple(note)): t(n,24,12.5+4*(len(note)-i),2.3)
        s.o={}
    def txt(s,x,px,py,h,al=TA.LEFT,rot=0,lay="TEKS"): s.m.add_text(x,height=h,rotation=rot,dxfattribs={"layer":lay,"style":"T"}).set_placement((px,py),align=al)
    def view(s,shape,v,at,label=None,scale=None):   # at = posisi kertas untuk pojok kiri-bawah bbox
        k=scale or s.k; V,H=hlr(shape,v); P=[q for g in V+H for q in g]; x0,y0=min(p[0] for p in P),min(p[1] for p in P); x1,y1=max(p[0] for p in P),max(p[1] for p in P)
        f=lambda p:(at[0]+(p[0]-x0)*k,at[1]+(p[1]-y0)*k); s.o[v]=f
        for g,l in((H,"TERSEMBUNYI"),(V,"GARIS")):
            for q in g: s.m.add_lwpolyline([f(p) for p in q],dxfattribs={"layer":l})
        if label: s.txt(label,at[0]+(x1-x0)*k/2,at[1]+(y1-y0)*k+(4 if v=="I" else 0) if v=="I" else at[1]-999,3,TA.BOTTOM_CENTER)
        return at[0],at[1],at[0]+(x1-x0)*k,at[1]+(y1-y0)*k
    def dim(s,v,a,b,off,ax,text="<>"):    # ax 'h' / 'v'; off = jarak garis ukur (mm kertas) dari titik a
        A,B=s.o[v](flat(v,a)),s.o[v](flat(v,b)); base=(A[0],A[1]+off) if ax=="h" else (A[0]+off,A[1])
        i=0 if ax=="h" else 1
        if A[i]>B[i]: A,B=B,A
        s.m.add_linear_dim(base=base,p1=A,p2=B,angle=0 if ax=="h" else 90,dimstyle="SG",text=text,dxfattribs={"layer":"UKURAN"}).render()
    def lead(s,v,p,dx,dy,text):
        A=s.o[v](flat(v,p)); E=(A[0]+dx,A[1]+dy); sg=1 if dx>=0 else -1; w=2
        s.m.add_line(A,E,dxfattribs={"layer":"UKURAN"}); s.m.add_line(E,(E[0]+sg*w,E[1]),dxfattribs={"layer":"UKURAN"}); s.m.add_circle(A,.5,dxfattribs={"layer":"UKURAN"})
        s.txt(text,E[0]+sg*(w+1),E[1],2.8,TA.MIDDLE_LEFT if sg>0 else TA.MIDDLE_RIGHT,lay="UKURAN")
    def center(s,v,p,r):
        A=s.o[v](flat(v,p)); r=r*s.k+2
        s.m.add_line((A[0]-r,A[1]),(A[0]+r,A[1]),dxfattribs={"layer":"SUMBU"}); s.m.add_line((A[0],A[1]-r),(A[0],A[1]+r),dxfattribs={"layer":"SUMBU"})
    def save(s,name):
        s.d.saveas(f"out/{name}.dxf")
        from ezdxf.addons.drawing import RenderContext, Frontend, layout, pymupdf, config
        cfg=config.Configuration(background_policy=config.BackgroundPolicy.WHITE,color_policy=config.ColorPolicy.COLOR,lineweight_scaling=1.0)
        be=pymupdf.PyMuPdfBackend(); Frontend(RenderContext(s.d),be,config=cfg).draw_layout(s.m)
        pg=layout.Page(420,297,layout.Units.mm,margins=layout.Margins(0,0,0,0)); 
        from ezdxf.math import BoundingBox2d
        open(f"out/{name}.pdf","wb").write(be.get_pdf_bytes(pg,settings=layout.Settings(scale=1,fit_page=False),render_box=BoundingBox2d([(0,0),(420,297)])))
        print("ok",name)

import cadquery as cq, spaghettiguard_cad as c, itertools
from spaghettiguard_cad import *
pcb=cq.importers.importStep("../../hardware/fabrication/SGIB_revC.step").translate((-50,140,1.45))
zp=FLOOR+STAND
pcb=pcb.translate((T+PCB_AT[0],T+PCB_AT[1],zp))
B=base(); L=lid().translate((0,0,OUT[2])); TR=tray().translate((T+TRAY_AT[0],T+TRAY_AT[1],FLOOR+4))
zo=FLOOR+4+3+5
ox,oy=T+TRAY_AT[0]+3,T+TRAY_AT[1]+3.5
opi=box(ox,oy,zo,56,89,1.6).union(box(ox+2,oy-2,zo+1.6,15,17,15.5)).union(box(ox+20,oy-2,zo+1.6,15,17,15.5)).union(box(ox+38,oy-2,zo+1.6,16,21,13.5)).union(box(ox+22,oy+42,zo+1.6,16,16,3)).union(box(ox+1,oy+30,zo+1.6,5,51,8.5))
esp=box(T+PCB_AT[0]+50,T+PCB_AT[1]+90-86,zp+1.6+10.5,63,28,1.6)
buck=box(T+20,T+104,FLOOR,40,28,12)
rel=box(T+110,T+104,FLOOR,28,28,26)
P={"base":B,"lid":L,"tray":TR,"pcb":pcb,"opi":opi,"buck":buck,"relay":rel}
if __name__=="__main__":
    for a,b in itertools.combinations(P,2):
        va=P[a].val() if a!="pcb" else None
        tot=0
        A=P[a].solids().vals(); Bz=P[b].solids().vals()
        for s in A:
            for t in Bz:
                x,y=s.BoundingBox(),t.BoundingBox()
                if x.xmin<y.xmax and y.xmin<x.xmax and x.ymin<y.ymax and y.ymin<x.ymax and x.zmin<y.zmax and y.zmin<x.zmax:
                    v=s.intersect(t).Volume(); tot+=v
                    if v>1: bb=s.intersect(t).BoundingBox(); print("  ",a,b,round(v,1),[round(q,1) for q in(bb.xmin,bb.ymin,bb.zmin,bb.xmax,bb.ymax,bb.zmax)])
        print(a,b,"interferensi",round(tot,2),"mm3")

"""Spaghetti Guard - model 3D parametrik (CadQuery). Semua ukuran dalam mm.
Ubah parameter di bagian PARAMETER lalu jalankan ulang: python spaghettiguard_cad.py"""
import cadquery as cq, os, sys
# ---------------- PARAMETER ----------------
T, FLOOR = 2.4, 2.4               # tebal dinding, tebal dasar/tutup
IN_X, IN_Y, IN_H = 196.0, 142.0, 38.0   # 41 mm di belakang PCB = ruang daya (buck 5 V, relai bed K1)
PCB = (120.0, 90.0, 1.6); PCB_AT = (8.0, 9.0); PCB_HOLES = [(3.5,3.5),(116.5,3.5),(3.5,86.5),(116.5,86.5)]
STAND = 6.0                       # tinggi standoff
OPI = (56.0, 89.0, 1.6)           # Orange Pi 5 Pro (89 x 56), sisi panjang searah Y
TRAY = (62.0, 96.0, 3.0); TRAY_AT = (132.0, 8.0)
INSERT = 4.0                      # lubang insert kuningan M3
FIT = 0.3                         # kelonggaran bibir tutup
OUT = (IN_X+2*T, IN_Y+2*T, FLOOR+IN_H)
BOSS = [(5,3.6),(IN_X-5,3.6),(5,IN_Y-3.6),(IN_X-5,IN_Y-3.6),(130,3.6),(130,IN_Y-3.6)]
TRAY_SCREW = [(4,4),(58,4),(4,92),(58,92)]
P = lambda x,y: (x+T, y+T)        # koordinat interior -> luar

def box(x,y,z,dx,dy,dz): return cq.Workplane("XY").box(dx,dy,dz,centered=False).translate((x,y,z))
def cyl(x,y,z,d,h): return cq.Workplane("XY").circle(d/2).extrude(h).translate((x,y,z))

def base():
    b = cq.Workplane("XY").box(*OUT,centered=False).edges("|Z").fillet(4)
    b = b.cut(cq.Workplane("XY").box(IN_X,IN_Y,IN_H+1,centered=False).edges("|Z").fillet(1.8).translate((T,T,FLOOR)))
    for x,y in PCB_HOLES:
        X,Y=P(PCB_AT[0]+x,PCB_AT[1]+y); b=b.union(cyl(X,Y,FLOOR-.01,8,STAND)).cut(cyl(X,Y,FLOOR,INSERT,STAND+1))
    for x,y in TRAY_SCREW:
        X,Y=P(TRAY_AT[0]+x,TRAY_AT[1]+y); b=b.union(cyl(X,Y,FLOOR-.01,7.6,4.0)).cut(cyl(X,Y,FLOOR-1.0,INSERT,6))
    for x,y in BOSS:
        X,Y=P(x,y); b=b.union(cq.Workplane("XY").box(8.6,8.6,IN_H-2.0,centered=(True,True,False)).translate((X,Y,FLOOR-.01)).intersect(cq.Workplane("XY").box(*OUT,centered=False))).cut(cyl(X,Y,OUT[2]-2-9,INSERT,12))
    z0 = FLOOR+STAND+1.6
    b = b.cut(box(-1,T+PCB_AT[1]+12,z0+1,T+2,76,11))                                   # kiri : J1 J11 J12 J2
    b = b.cut(box(T+22,OUT[1]-T-1,z0+3,66,T+2,11))                           # belakang: kabel JST J5 J9 J6 J4 J7 + J8
    b = b.cut(box(T+TRAY_AT[0]+4,-1,FLOOR+8,54,T+2,24))                                # depan : USB / Ethernet Orange Pi
    b = b.cut(box(OUT[0]-T-1,T+TRAY_AT[1]+18,FLOOR+8,T+2,66,14))                       # kanan : USB-C / HDMI
    for i in range(7): b = b.cut(box(T+22+i*13,-1,FLOOR+12,7,T+2,16))                  # ventilasi depan sisi SGIB
    for i in range(9): b = b.cut(box(T+100+i*10,OUT[1]-T-1,FLOOR+10,5,T+2,18))         # ventilasi belakang ruang daya
    for x in (16,48):                                                                  # slot pengikat (zip tie) modul buck
        for y in (103,133): X,Y=P(x,y); b=b.cut(cq.Workplane("XY").slot2D(10,3.2,0).extrude(9).translate((X,Y,-1)))
    X,Y=P(104,118); b=b.cut(cyl(X,Y,-1,5.3,9))                                         # baut M5 telinga relai K1
    for x in (30.0, OUT[0]-30.0):                                                      # telinga M5 ke profil aluminium
        for y,s in((0,-1),(OUT[1],1)):
            e = cq.Workplane("XY").box(24,16+3,5,centered=(True,False,False)).edges("|Z").fillet(3).translate((x,-16 if s<0 else OUT[1]-3,0))
            sl= cq.Workplane("XY").slot2D(10,5.5,0).extrude(8).translate((x,y+s*8,-1))
            b = b.union(e.cut(cq.Workplane("XY").box(IN_X,IN_Y,9,centered=False).translate((T,T,FLOOR)))).cut(sl)
    return b

def lid():
    l = cq.Workplane("XY").box(OUT[0],OUT[1],FLOOR,centered=False).edges("|Z").fillet(4)
    lip = cq.Workplane("XY").box(IN_X-2*FIT,IN_Y-2*FIT,2.0,centered=False).edges("|Z").fillet(1.6).translate((T+FIT,T+FIT,-1.8))
    lip = lip.cut(box(T+FIT+1.6,T+FIT+1.6,-3,IN_X-2*FIT-3.2,IN_Y-2*FIT-3.2,4))
    for x,y in BOSS: lip = lip.cut(box(T+x-4.8,T+y-4.8,-3,9.6,9.6,4))
    l = l.union(lip)
    for x,y in BOSS:
        X,Y=P(x,y); l=l.cut(cyl(X,Y,-3,3.4,9)).cut(cq.Workplane("XY").workplane(offset=FLOOR-1.6).circle(1.7).workplane(offset=1.61).circle(3.2).loft().translate((X,Y,0)))
    B=lambda x,yk: P(PCB_AT[0]+x, PCB_AT[1]+PCB[1]-yk)       # koordinat KiCad (y ke bawah) -> casing
    for yk in(34.0,41.0): X,Y=B(96.3,yk); l=l.cut(cyl(X,Y,-1,3.3,6))                   # LED1, LED2
    X,Y=B(67.8,48.0)
    for i in range(-2,3):
        for j in range(-2,3):
            if i*i+j*j<=5: l=l.cut(cyl(X+i*3.4,Y+j*3.4,-1,1.8,6))                      # kisi buzzer
    X,Y=B(104,52); l=l.cut(cyl(X,Y,-1,12.3,6))                                         # tombol RESET 12 mm
    for i in range(9): l=l.cut(cq.Workplane("XY").slot2D(44,3,0).extrude(8).translate((T+TRAY_AT[0]+31,T+TRAY_AT[1]+18+i*7.5,-2)))
    for i in range(5): l=l.cut(cq.Workplane("XY").slot2D(26,3,0).extrude(8).translate((T+PCB_AT[0]+22,T+PCB_AT[1]+52+i*7,-2)))
    return l

def tray():
    t = cq.Workplane("XY").box(*TRAY,centered=False).edges("|Z").fillet(3)
    t = t.cut(box(16,24,-1,30,48,6))
    for x,y in TRAY_SCREW: t=t.cut(cyl(x,y,-1,3.4,8))
    # slot M2.5: jarak antar-baris X 46..52 mm, Y 56..80 mm -> disetel ke pola lubang papan sebenarnya
    for sx in(-1,1):
        t=t.cut(cq.Workplane("XY").slot2D(6+2.7,2.7,0).extrude(8).translate((31+sx*24.5,12.5,-1)))
        for y in (74.5,): t=t.cut(cq.Workplane("XY").slot2D(24+2.7,2.7,90).extrude(8).translate((31+sx*24.5,y,-1)))
    return t

ARM_H = 150.0
def cam_arm():
    foot = cq.Workplane("XY").box(40,40,6,centered=(True,True,False)).edges("|Z").fillet(4)
    for y in(-10,10): foot=foot.cut(cyl(0+0,y,-1,5.5,9)).cut(cyl(0,y,4.0,10,4)) if False else foot.cut(cyl(-10,y,-1,5.5,9))
    mast = cq.Workplane("XY").box(12,24,ARM_H,centered=(True,True,False)).edges("|Z").fillet(3).translate((12,0,0))
    mast = mast.cut(cq.Workplane("YZ").slot2D(ARM_H-62,5.4,90).extrude(30).translate((0,0,ARM_H/2+24)))
    rib = cq.Workplane("XZ").polyline([(-3,5.9),(6.5,5.9),(6.5,40)]).close().extrude(3,both=True)
    return foot.union(mast).union(rib)

def cam_head():
    c = cq.Workplane("XY").box(8,24,34,centered=(True,True,False)).edges("|X").fillet(4)
    c = c.cut(cq.Workplane("YZ").circle(2.7).extrude(20,both=True).translate((0,0,24)))
    p = cq.Workplane("XY").box(46,24,6,centered=(False,True,False)).edges("|Z").fillet(4).translate((-4,0,0))
    c = c.union(p); g = cq.Workplane("XZ").polyline([(3.9,5.9),(18,5.9),(3.9,20)]).close().extrude(2.5,both=True).translate((0,9.5,0))
    c = c.union(g).union(g.mirror("XZ"))
    return c.cut(cq.Workplane("XY").slot2D(18+6.6,6.6,0).extrude(20).translate((29,0,-1)))   # slot sekrup tripod 1/4 inci

def estop():
    b = cq.Workplane("XY").box(60,60,58,centered=(True,True,False)).edges("|Z").fillet(5)
    b = b.cut(cq.Workplane("XY").box(54,54,56,centered=(True,True,False)).edges("|Z").fillet(2.5).translate((0,0,-1)))
    b = b.cut(cyl(0,0,50,22.4,12)).cut(cq.Workplane("XZ").circle(4).extrude(60).translate((0,0,12)))
    for sx in(-1,1):
        e=cq.Workplane("XY").box(20,22,5,centered=(True,True,False)).edges("|Z").fillet(3).translate((sx*37,0,0))
        b=b.union(e.cut(box(-27,-27,-1,54,54,9))).cut(cyl(sx*39,0,-1,5.5,9))
    return b

PARTS = {"01_Base":base,"02_Tutup":lid,"03_Tray_OrangePi":tray,"04_Lengan_Kamera":cam_arm,"05_Kepala_Kamera":cam_head,"06_Rumah_E-STOP":estop}
if __name__=="__main__":
    os.makedirs("out",exist_ok=True); S={}
    for n,f in PARTS.items():
        s=f(); S[n]=s; v=s.val(); bb=v.BoundingBox()
        print(f"{n:20s} valid={v.isValid()} solid={len(s.solids().vals())} {bb.xlen:.1f}x{bb.ylen:.1f}x{bb.zlen:.1f} mm vol={v.Volume()/1000:.1f} cm3")
        cq.exporters.export(s,f"out/{n}.step"); cq.exporters.export(s,f"out/{n}.stl",tolerance=0.05,angularTolerance=0.2)

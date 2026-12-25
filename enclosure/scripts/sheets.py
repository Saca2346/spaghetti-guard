from drawing import *
X,Y,Z=OUT; TOT=7
def sB():
    b=base().val(); s=Sheet("BASE CASING",2,.5,total=TOT,note=("Lubang insert kuningan M3: Ø4 (6 boss tutup, 4 standoff PCB, 4 post tray). Radius luar R4.","Cetak posisi datar, lapisan 0,2 mm, infill 25%, 4 perimeter."))
    s.view(b,"F",(72,236)); s.view(b,"T",(72,112)); s.view(b,"L",(205,236)); s.view(b,"I",(236,92),"Isometri (1:1,5)",1/1.5)
    s.dim("F",(0,0,Z),(X,0,Z),12,"h"); s.dim("F",(0,0,0),(0,0,Z),-10,"v"); s.dim("L",(0,-16,Z-Z),(0,Y+16,0),-9,"h"); s.dim("L",(0,0,Z),(0,Y,Z),8,"h")
    s.dim("T",(0,0,0),(0,Y,0),-10,"v"); s.dim("T",(30,-8,0),(X-30,-8,0),-10,"h"); 
    p=[(T+PCB_AT[0]+a,T+PCB_AT[1]+q,8) for a,q in PCB_HOLES]
    s.dim("T",p[0],p[1],-32,"h"); s.dim("T",(0,0,0),(p[0][0],0,0),-24.5,"h"); s.dim("T",p[1],p[3],8,"v"); s.dim("T",(X,0,0),(X,p[1][1],0),10,"v"); 
    q=[(T+TRAY_AT[0]+a,T+TRAY_AT[1]+r,5) for a,r in TRAY_SCREW]; s.dim("T",q[2],q[3],7,"h"); s.dim("T",q[3],q[1],22,"v")
    s.lead("T",(30,Y+8,0),14,12,"4x slot 5,5x10 (M5)"); s.lead("T",(T+104,T+118,0),62,22,"Ø5,3 (relai K1)"); s.lead("T",(T+16,T+133,0),-22,14,"4x slot 3,2") 
    for a in p: s.center("T",a,4)
    for a in q: s.center("T",a,3.8)
    return s
def sL():
    l=lid().val(); s=Sheet("TUTUP CASING",3,.5,total=TOT,note=("6 lubang Ø3,4 countersunk Ø6,4 untuk baut M3x10. Bibir 1,6 x 1,8 mm, kelonggaran 0,3 mm.","Cetak terbalik (sisi luar menghadap bed)."))
    s.view(l,"F",(62,250)); s.view(l,"T",(62,134)); s.view(l,"L",(205,250)); s.view(l,"I",(236,100),"Isometri (1:1,5)",1/1.5)
    s.dim("F",(0,0,FLOOR),(X,0,FLOOR),9,"h"); s.dim("T",(0,0,0),(0,Y,0),-10,"v"); s.dim("L",(0,0,FLOOR),(0,Y,FLOOR),9,"h"); s.dim("F",(X,0,0),(X,0,FLOOR),9,"v")
    b=[(T+x,T+y,0) for x,y in BOSS]; s.dim("T",b[0],b[4],-12,"h"); s.dim("T",b[4],b[1],-12,"h"); s.dim("T",b[1],b[3],12,"v")
    r=(T+PCB_AT[0]+104,T+PCB_AT[1]+90-52,0); s.lead("T",r,68,30,"Ø12,3 RESET"); s.dim("T",(0,0,0),r,-22,"h"); s.dim("T",(X,0,0),(X,r[1],0),22,"v")
    s.lead("T",(T+PCB_AT[0]+96.3,T+PCB_AT[1]+56,0),-4,72,"2x Ø3,3 LED"); s.lead("T",(T+PCB_AT[0]+67.8,T+PCB_AT[1]+42,0),-14,62,"21x Ø1,8 buzzer"); s.lead("T",(T+TRAY_AT[0]+31,T+TRAY_AT[1]+78,0),22,44,"9x slot 3x44")
    for a in b+[r]: s.center("T",a,3)
    return s
def sT():
    t=tray().val(); s=Sheet("TRAY ORANGE PI 5 PRO",4,1,total=TOT,note=("Papan 89x56 mm. Slot M2,5 dapat digeser: ukur pola lubang papan Anda sebelum mengunci baut.",))
    s.view(t,"F",(60,262)); s.view(t,"T",(60,150)); s.view(t,"L",(180,262)); s.view(t,"I",(290,150),"Isometri (1:1)",1)
    s.dim("F",(0,0,3),(62,0,3),8,"h"); s.dim("F",(62,0,0),(62,0,3),8,"v"); s.dim("T",(0,0,0),(0,96,0),-20,"v"); s.dim("T",(4,4,0),(4,92,0),-13.5,"v"); s.dim("T",(4,4,0),(58,4,0),-12,"h"); s.dim("T",(6.5,12.5,0),(55.5,12.5,0),-28,"h")
    s.dim("T",(62,0,0),(62,12.5,0),10,"v"); s.dim("T",(62,12.5,0),(62,74.5,0),10,"v"); s.dim("T",(16,24,0),(46,24,0),12,"h"); s.dim("T",(46,24,0),(46,72,0),-7,"v"); s.lead("T",(58,92,0),20,6,"4x Ø3,4 (M3)"); s.lead("T",(55.5,82,0),26,-2,"4 slot 2,7 (M2,5)")
    for a in TRAY_SCREW: s.center("T",(*a,0),1.7)
    return s
def sA():
    a=cam_arm().val(); s=Sheet("LENGAN KAMERA",5,1,total=TOT,note=("Dipasang ke profil 2040/4040 Ender 3 Pro dengan 2 baut M5 + T-nut. Cetak rebah (mast mendatar) agar kuat terhadap lentur.",))
    s.view(a,"F",(70,112)); s.view(a,"T",(70,58)); s.view(a,"L",(165,112)); s.view(a,"I",(290,90),"Isometri (1:1)",1)
    s.dim("F",(-20,0,0),(-20,0,150),-14,"v"); s.dim("F",(20,0,0),(20,0,6),9,"v"); s.dim("F",(6,0,150),(18,0,150),8,"h"); s.dim("L",(0,-12,150),(0,12,150),8,"h"); s.dim("L",(0,0,55),(0,0,143),24,"v","<>"); 
    s.dim("T",(-20,-20,0),(20,-20,0),-8,"h"); s.dim("T",(20,-20,0),(20,20,0),9,"v"); s.dim("T",(-10,-10,0),(-10,10,0),-18,"v"); s.lead("T",(-10,10,0),-8,16,"2x Ø5,5"); s.lead("L",(0,0,100),-22,10,"slot 5,4 (M5)")
    for y in(-10,10): s.center("T",(-10,y,0),2.7)
    return s
def sK():
    a=cam_head().val(); s=Sheet("KEPALA KAMERA",6,2,total=TOT,note=("Slot 6,6 mm untuk sekrup tripod 1/4 inci-20 UNC webcam. Kemiringan diatur lewat baut M5.",))
    s.view(a,"F",(50,200)); s.view(a,"T",(50,120)); s.view(a,"L",(180,200)); s.view(a,"I",(285,130),"Isometri (2:1)",2)
    s.dim("F",(-4,0,34),(42,0,34),22 if False else 8,"h"); s.dim("F",(-4,0,0),(-4,0,34),-10,"v"); s.dim("F",(42,0,0),(42,0,6),9,"v"); s.dim("T",(42,-12,0),(42,12,0),10,"v"); s.dim("T",(-4,-12,0),(29,-12,0),-10,"h"); s.dim("L",(0,0,0),(0,0,24),44,"v"); s.lead("L",(0,0,24),30,22,"Ø5,4 (M5)"); s.lead("T",(29,0,0),20,-34,"slot 6,6x24,6")
    s.center("L",(0,0,24),2.7); s.center("T",(29,0,0),3.3); return s
def sE():
    a=estop().val(); s=Sheet("RUMAH E-STOP",7,1,total=TOT,note=("Untuk tombol jamur 22 mm kontak NC (hubungkan ke J4 SGIB rev C). Dinding 3 mm.",))
    s.view(a,"F",(55,195)); s.view(a,"T",(55,100)); s.view(a,"L",(185,195)); s.view(a,"I",(290,130),"Isometri (1:1)",1)
    s.dim("F",(-47,0,0),(47,0,0),71 if False else -9,"h"); s.dim("F",(-30,0,58),(30,0,58),9,"h"); s.dim("F",(-47,0,0),(-47,0,58),-9,"v"); s.dim("F",(47,0,0),(47,0,5),9,"v"); s.dim("L",(0,-30,58),(0,30,58),9,"h"); s.dim("T",(-39,0,0),(39,0,0),-40,"h"); s.lead("T",(0,0,0),62,22,"Ø22,4"); s.lead("T",(39,0,0),16,-14,"2x Ø5,5 (M5)"); s.lead("F",(0,0,12),62,8,"Ø8 kabel")
    s.center("T",(0,0,0),11.2); [s.center("T",(x,0,0),2.7) for x in(-39,39)]; return s
def sAs():
    import assy; Pp=assy.P; s=Sheet("SUSUNAN & DAFTAR KOMPONEN",1,.4,mat="-",sktext="1:1,2",total=TOT,note=("Kabel bed (9,2 A) memakai AWG16 dan melewati sekring 15 A sebelum relai K1.",))
    from OCP.HLRBRep import HLRBRep_PolyAlgo
    up=lambda w,z:w.translate((0,0,z)); parts=[up(Pp["base"],0),up(Pp["tray"],30),up(Pp["opi"],52),up(Pp["pcb"],55),Pp["buck"].translate((-25,95,25)),Pp["relay"].translate((-30,95,25)),up(Pp["lid"],120)]
    comp=cq.Compound.makeCompound([v for w in parts for v in w.vals()]); s.k=1/1.2; bb=s.view(comp,"I",(34,52),None,1/1.2)
    n=VIEW["I"][0]; l=math.hypot(n[0],n[1]); xd=(-n[1]/l,n[0]/l,0); ln=math.sqrt(sum(a*a for a in n)); nn=[a/ln for a in n]; yd=(nn[1]*xd[2]-nn[2]*xd[1],nn[2]*xd[0]-nn[0]*xd[2],nn[0]*xd[1]-nn[1]*xd[0])
    pr=lambda p:s.o["I"]((sum(a*b for a,b in zip(p,xd)),sum(a*b for a,b in zip(p,yd))))
    B=[("1",(0,20,8),(-16,-14)),("2",(20,20,162),(-14,-16)),("3",(T+TRAY_AT[0]+58,T+TRAY_AT[1]+6,39),(26,-8)),("4",(12,14,65),(-62,-8)),("5",(X-22,60,74),(30,14)),("6",(T+5,T+213,37),(-14,14)),("7",(T+90,T+213,51),(-14,14))]
    for i,p,(dx,dy) in B:
        A=pr(p); E=(A[0]+dx,A[1]+dy); s.m.add_line(A,E,dxfattribs={"layer":"UKURAN"}); s.m.add_circle(A,.6,dxfattribs={"layer":"UKURAN"})
        r=4; h=math.hypot(dx,dy); C=(E[0]+dx/h*r,E[1]+dy/h*r); s.m.add_circle(C,r,dxfattribs={"layer":"UKURAN"}); s.txt(i,C[0],C[1],3.4,TA.MIDDLE_CENTER,lay="UKURAN")
    rows=[("No","Komponen","Jml","Keterangan"),("1","Base casing","1","PETG, lembar 2"),("2","Tutup casing","1","PETG, lembar 3"),("3","Tray Orange Pi","1","PETG, lembar 4"),("4","PCB SGIB rev C + ESP32-S3-DevKitC-1","1","120 x 90 mm"),("5","Orange Pi 5 Pro","1","89 x 56 mm"),("6","Modul buck 24 V ke 5 V / 5 A","1","diikat zip tie"),("7","Relai otomotif 24 V, kontak NO (87)","1","seri kabel BED+"),("8","Lengan kamera","1","PETG, lembar 5"),("9","Kepala kamera","1","PETG, lembar 6"),("10","Rumah E-STOP","1","PETG, lembar 7"),("11","Insert kuningan M3 + baut M3x10","14","tutup, PCB, tray"),("12","Baut M5 + T-nut","8+","ke profil printer")]
    x0,y0=290,270; cw=(9,62,10,34)
    for r,row in enumerate(rows):
        y=y0-r*6.4; xx=x0
        for w,tx in zip(cw,row): s.m.add_lwpolyline([(xx,y),(xx+w,y),(xx+w,y+6.4),(xx,y+6.4)],close=True,dxfattribs={"layer":"TEKS"}); s.txt(tx,xx+1.3,y+2,2.3 if len(tx)<32 else 1.95); xx+=w
    return s
if __name__=="__main__":
    import sys
    for n,f in(("GK-01_Susunan",sAs),("GK-02_Base",sB),("GK-03_Tutup",sL),("GK-04_Tray",sT),("GK-05_Lengan_Kamera",sA),("GK-06_Kepala_Kamera",sK),("GK-07_Rumah_E-STOP",sE)):
        if len(sys.argv)>1 and sys.argv[1] not in n: continue
        f().save(n)

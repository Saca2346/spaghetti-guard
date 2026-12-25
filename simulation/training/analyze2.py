"""Analisis multi-seed + tingkat rangkaian frame. Menulis out/analysis2.json"""
import json, numpy as np, os, sys, math
from scipy.stats import binomtest
SE=[s for s in (42,7,2026) if os.path.exists(f"out/extra_mobilenetv2_035_s{s}.npz")]
def wil(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/2/n)/d; h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return [c-h,c+h]
def met(y,p):
    tp=int(((p==1)&(y==1)).sum()); tn=int(((p==0)&(y==0)).sum()); fp=int(((p==1)&(y==0)).sum()); fn=int(((p==0)&(y==1)).sum())
    P=tp/(tp+fp); R=tp/(tp+fn); return dict(acc=(tp+tn)/len(y),prec=P,rec=R,f1=2*P*R/(P+R),fpr=fp/(fp+tn),cm=[tn,fp,fn,tp],ci=wil(tp+tn,len(y)))
def first_k(h,K):   # indeks frame saat K positif berturut-turut pertama tercapai; -1 bila tidak
    r=0
    for i,v in enumerate(h):
        r=r+1 if v else 0
        if r>=K: return i
    return -1
def seqm(N,F,tau,K):
    a=[first_k(x>tau,K) for x in N]; T=sum((i+1) if i>=0 else N.shape[1] for i in a); fs=sum(i>=0 for i in a)
    d=np.array([first_k(x>tau,K) for x in F]); det=d>=0; dd=d[det]+1
    return dict(tau=tau,K=K,false_scenes=fs,n=len(a),false_per_h=fs/(T/3600),miss=int((~det).sum()),nf=len(d),delay_med=float(np.median(dd)) if len(dd) else None,delay_p90=float(np.percentile(dd,90)) if len(dd) else None,delay_mean=float(dd.mean()) if len(dd) else None)
R={"seeds":SE,"mb":{},"cnn":{}}
for s in SE:
    E=np.load(f"out/extra_mobilenetv2_035_s{s}.npz"); y=E["y"]; q=(E["p_int8"]>.5).astype(int); f=(E["p_fp32"]>.5).astype(int)
    b=int(((f==y)&(q!=y)).sum()); c=int(((f!=y)&(q==y)).sum())
    r=dict(int8=met(y,q),fp32=met(y,f),mcnemar=[b,c,float(binomtest(min(b,c),b+c).pvalue) if b+c else 1.0],agree=float((q==f).mean()))
    r["sev"]=[(lo,hi,int(((y==1)&(E["s"]>=lo)&(E["s"]<hi)).sum()),float(q[(y==1)&(E["s"]>=lo)&(E["s"]<hi)].mean())) for lo,hi in((.15,.35),(.35,.55),(.55,.75),(.75,1.01))]
    G=[seqm(E["seq_normal_dev"],E["seq_fail_dev"],t,K) for t in(.5,.7,.8,.9,.95,.99) for K in(1,3,5,10,15,20,30)]
    best=min(G,key=lambda g:(g["false_scenes"]+g["miss"],g["delay_med"] or 1e9)); r["sel"]=best
    ev=lambda t,K: seqm(E["seq_normal_eval"],E["seq_fail_eval"],t,K)
    r["eval_sel"]=ev(best["tau"],best["K"]); r["eval_K5"]=ev(.5,5); r["eval_table"]=[ev(.5,K) for K in(1,3,5,10,20,30)]+[ev(t,5) for t in(.7,.8,.9,.95,.99)]
    N=E["seq_normal_eval"]>.5; r["frame_fpr_seq"]=float(N.mean()); per=N.mean(1); r["scene_fpr_dist"]=[float((per==0).mean()),float((per>.5).mean())]
    m=N.mean(); x=N-N.mean(); r["lag1"]=float((x[:,1:]*x[:,:-1]).mean()/(m*(1-m))) if 0<m<1 else None
    r["indep_K5_per_h"]=3600*float(N.mean())**5*(1-float(N.mean()))
    j=json.load(open(f"out/results_mobilenetv2_035_s{s}.json")); r["test400"]={k:v["accuracy"] for k,v in j["ptq"].items()}; r["test400"]["fp32"]=j["fp32"]["accuracy"]; r["test400"]["tflite"]=j["tflite_int8_affine_per_channel"]["accuracy"]; r["final"]=j["final_int8_key"]; r["calib"]=j["ptq_best_calib"]; r["epochs"]=j["epochs_run"]; r["tfl_bytes"]=j["tflite_bytes"]
    R["mb"][s]=r
for s in (42,7,2026):
    p=f"out/extra_std_cnn_s{s}.npz"
    if os.path.exists(p):
        E=np.load(p); y=E["y"]; R["cnn"][s]=dict(int8=met(y,(E["p_int8"]>.5).astype(int)),fp32=met(y,(E["p_fp32"]>.5).astype(int)))
json.dump(R,open("out/analysis2.json","w"),indent=1)
if __name__=="__main__":
    for s in SE:
        r=R["mb"][s]; print("== seed",s,"int8",{k:(round(v,4) if isinstance(v,float) else v) for k,v in r["int8"].items()},"\n fp32 acc",r["fp32"]["acc"],"mcn",r["mcnemar"],"\n sev",r["sev"],"\n lag1",r["lag1"],"fprseq",r["frame_fpr_seq"],"dist",r["scene_fpr_dist"],"indepK5/h",r["indep_K5_per_h"],"\n sel",r["sel"],"\n eval_sel",r["eval_sel"]); [print("  ",t) for t in r["eval_table"]]; print(" 400:",r["test400"],r["final"])
    for s,r in R["cnn"].items(): print("cnn",s,r)

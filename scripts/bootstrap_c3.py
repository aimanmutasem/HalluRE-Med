
"""Reviewer 3, Comment 3: balanced accuracy and paired, document-clustered bootstrap CIs
for HalluRE-Med detection (binary), type classification and end-to-end RE (strict).
Usage (from the repository root):
  python scripts/bootstrap_c3.py <Results dir> data outputs/c3"""
import json, re, sys, os, itertools, numpy as np, pandas as pd
RES, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
B, SEED = 2000, 42
DS = ["CHEMPROT","DCE","DDI","BIORED"]
CATS = ["relation_hallucination","incompleteness","overgeneration","context_induced"]
DET = {"Qwen3.6-27B":"Qwen3.6-27B","GPT-4.1-mini":"gpt-4.1-mini","Gemma-3-12B":"gemma-3-12b-it","Gemma-4-E4B":"gemma-4-E4B-it",
 "Qwen3-8B":"Qwen3-8B","Llama-3.1-8B":"Llama-3.1-8B-Instruct","Med42-8B":"Llama3-Med42-8B","TxGemma-9B":"txgemma-9b-chat","UltraMedical-8B":"Llama-3.1-8B-UltraMedical"}
RED = dict(DET, **{"Qwen3.6-27B":"Qwen36_27B","GPT-4.1-mini":"re_eval_ChtGPT4.1"})
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def doc_of(s): return re.sub(r"\.s\d+$","",s) if s.startswith("DDI_") else s
bins, types = {}, {}
for m,d in DET.items():
    df = pd.DataFrame(jl(f"{RES}/outputs_task2/{d}/detection_predictions.jsonl"))
    bins[m] = df[df.task=="binary"].set_index("instance_id"); types[m] = df[df.task=="type"].set_index("instance_id")
re_s = {}
for m,d in RED.items():
    x = pd.DataFrame(jl(f"{RES}/outputs_task1/{d}/predictions_all_all_no_context_text_only.jsonl")).set_index("benchmark_id")
    nd = x.dropped_predictions.map(lambda v: len(v) if isinstance(v,list) else 0)
    mf = pd.to_numeric(x.mapping_failures, errors="coerce").fillna(0)
    re_s[m] = pd.DataFrame({"dataset":x.dataset,"tp":x.tp.astype(int),"fp":(x.fp.astype(int)+nd+mf).astype(int),"fn":x.fn.astype(int)})  # strict: dropped = FP
ref = bins["Qwen3.6-27B"]; tref = types["Qwen3.6-27B"]; rref = re_s["Qwen3.6-27B"].index
docs = pd.Index(sorted(set(ref.source_id.map(doc_of)) | set(rref.map(doc_of)))); C = len(docs)
dds = np.array([d.split("_")[0] for d in docs])
rng = np.random.default_rng(SEED); W = np.zeros((B,C), dtype=np.int32)
for ds in DS:                                    # stratified by corpus, clusters = original documents
    idx = np.where(dds==ds)[0]; draws = rng.integers(0,len(idx),size=(B,len(idx)))
    for b in range(B): W[b] += np.bincount(idx[draws[b]], minlength=C).astype(np.int32)
cs = lambda cl,v: np.bincount(cl, weights=np.asarray(v,float), minlength=C)
icl = docs.get_indexer(ref.source_id.map(doc_of)); tcl = docs.get_indexer(tref.source_id.map(doc_of)); rcl = docs.get_indexer(rref.map(doc_of))
def binm(T):
    tp,fp,tn,npos,nneg = T
    rec, spec = tp/npos, tn/nneg; prec = tp/np.maximum(tp+fp,1e-12)
    return dict(acc=(tp+tn)/(npos+nneg), F1=2*prec*rec/np.maximum(prec+rec,1e-12), BA=(rec+spec)/2, P=prec, R=rec, spec=spec)
def bstats(y,pos,neg,cl): return np.vstack([cs(cl,y&pos),cs(cl,~y&pos),cs(cl,~y&neg),cs(cl,y),cs(cl,~y)])
top1 = lambda t: np.array([x[0] if isinstance(x,list) and len(x) else "" for x in t.pred_types])
PT, BS = {}, {}
for m in DET:
    b = bins[m].loc[ref.index]; y = (b.gold.astype(str)=="True").values; p = b.pred.astype(str).str.lower().values
    S = bstats(y,p=="true",p=="false",icl); PT[m] = {k:float(v) for k,v in binm(S.sum(1)).items()}; BS[m] = binm((W@S.T).T)
    t = types[m].loc[tref.index]; g = t.gold_category.values; pr = top1(t); fpt, fbs = [], []
    for c in CATS:
        S = np.vstack([cs(tcl,(g==c)&(pr==c)), cs(tcl,(g!=c)&(pr==c)), cs(tcl,(g==c)&(pr!=c))])
        tp,fp,fn = S.sum(1); fpt.append(2*tp/max(2*tp+fp+fn,1e-12)); tp,fp,fn = (W@S.T).T; fbs.append(2*tp/np.maximum(2*tp+fp+fn,1e-12))
    PT[m]["typeF1"] = float(np.mean(fpt)); PT[m]["typeF1_cat"] = [float(v) for v in fpt]; BS[m]["typeF1"] = np.mean(fbs,axis=0)
    x = re_s[m].loc[rref]; rpt, rbs = [], []
    for ds in DS:
        mk = (x.dataset.values==ds)
        S = np.vstack([cs(rcl,x.tp.values*mk), cs(rcl,x.fp.values*mk), cs(rcl,x.fn.values*mk)])
        tp,fp,fn = S.sum(1); rpt.append(2*tp/(2*tp+fp+fn)); tp,fp,fn = (W@S.T).T; rbs.append(2*tp/np.maximum(2*tp+fp+fn,1e-12))
    PT[m]["REmacro"] = float(np.mean(rpt)); BS[m]["REmacro"] = np.mean(rbs,axis=0)
# empty-relation rule (needs hallure_canon on sys.path)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # hallure_canon.py lives next to this script
from hallure_canon import canonical_relations
recs = {r["benchmark_id"]:r for r in jl(f"{DATA}/unified_RE_benchmark.jsonl")+jl(f"{DATA}/re_hallu_benchmark.jsonl")}
ne = np.array([len(canonical_relations(recs[i[:-4] if i.endswith("_NEG") else i]))>0 for i in ref.index])
y = (ref.gold.astype(str)=="True").values; S = bstats(y,ne,~ne,icl)
PT["Empty-set rule"] = {k:float(v) for k,v in binm(S.sum(1)).items()}; BS["Empty-set rule"] = binm((W@S.T).T)
q = lambda a: (float(np.percentile(a,2.5)), float(np.percentile(a,97.5)))
rows = []
for m in PT:
    r = {"model":m}
    for k in ["acc","BA","F1","typeF1","REmacro"]:
        if k in PT[m]: r[k] = round(PT[m][k],3); lo,hi = q(BS[m][k]); r[k+"_lo"] = round(lo,3); r[k+"_hi"] = round(hi,3)
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/ci95_all_instance.csv", index=False)
P = []
def pdf(lab,a,b): d=a-b; lo,hi=q(d); P.append(dict(comparison=lab,diff=round(float(d.mean()),3),lo=round(lo,3),hi=round(hi,3),resolved=bool(lo>0 or hi<0)))
pdf("BA Qwen3.6-27B - Gemma-3-12B", BS["Qwen3.6-27B"]["BA"], BS["Gemma-3-12B"]["BA"])
pdf("BA Empty-set rule - Qwen3.6-27B", BS["Empty-set rule"]["BA"], BS["Qwen3.6-27B"]["BA"])
pdf("F1 Gemma-3-12B - Qwen3.6-27B", BS["Gemma-3-12B"]["F1"], BS["Qwen3.6-27B"]["F1"])
pdf("typeF1 Qwen3.6-27B - GPT-4.1-mini", BS["Qwen3.6-27B"]["typeF1"], BS["GPT-4.1-mini"]["typeF1"])
for a,b in itertools.combinations(list(DET),2): pdf(f"REmacro {a} - {b}", BS[a]["REmacro"], BS[b]["REmacro"])
pd.DataFrame(P).to_csv(f"{OUT}/paired_differences.csv", index=False)
pd.DataFrame([{"model":m,**dict(zip(["RH","IC","OG","CI"],[round(v,3) for v in PT[m]["typeF1_cat"]])),"macro":round(PT[m]["typeF1"],3)} for m in DET]).to_csv(f"{OUT}/table13_top1_all_instances.csv", index=False)
print("clusters", C)

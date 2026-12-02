"""M7 player-aware Seq2Event window head and M8 count-anchored Markov rollout.

Train and score each provider independently. No model or prediction from a previous
study is loaded. The only fitted inputs are the current study's frozen core priors.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
MARKS = ["short_pass","long_pass","head_pass","cross","through_ball","touch","shot","take_on","clearance","carry"]
EPOCHS = [4, 8, 16, 32]
SEED = 71029


def halves(minute):
    period = 1 if minute < 45 else 2
    return period, (minute - 45 * (period - 1)) * 60


def source_dirs(source, stage):
    leagues = {"wys":["eng","fra","ger"],"sb":["eng"]}[source]
    if stage == "confirm":
        leagues = {"wys":["eng","fra","ger","ita","esp"],"sb":["eng","fra","ita","esp"]}[source]
    prefix = "wy" if source == "wys" else "sb"
    return [(v, ROOT/"data"/f"{prefix}_{v}") for v in leagues]


def build(path, stage, league, cfg):
    import core
    p = core.load_panel(path/"panel.npz")
    if stage == "fit":
        t,v,_ = core.calibration_masks(p,league)
        mask = t|v
    elif stage == "dev":
        _,_,mask = core.calibration_masks(p,league)
    else:
        mask = p["split"].astype(str)=="confirm"
    original = np.flatnonzero(mask)
    p = core.take(p,original)
    prior = core.predict(p,cfg,["M1"])["M1"]
    fixture_ids = np.unique(p["match_id"]).tolist()
    ev = pd.read_parquet(path/"actions.parquet", filters=[("match_id","in",fixture_ids),("primary","==",True)])
    ev = ev.sort_values(["match_id","period","sec","seq"])
    groups = {(int(m),int(h)):g for (m,h),g in ev.groupby(["match_id","period"],sort=False)}
    marks = {a:i for i,a in enumerate(MARKS)}
    sequences, targets = [], []
    for n,(mid,team,minute) in enumerate(zip(p["match_id"],p["team_id"],p["minute"])):
        h,cut = halves(minute)
        g = groups[(int(mid),h)]
        sec = g.sec.to_numpy()
        st = np.searchsorted(sec,cut-900)
        end = np.searchsorted(sec,cut-2,side="left")
        hist = g.iloc[st:end]
        slot = {int(pid):i for i,pid in enumerate(p["players"][n]) if pid>0}
        def encode(g):
            is_own = g.team_id.to_numpy()==team
            players = g.player_id.map(slot).fillna(11).to_numpy(int)
            return np.where(is_own,players,12), g.z.to_numpy(int)
        who,z = encode(hist)
        mk = hist.mark.map(marks)
        if mk.isna().any():
            raise ValueError(str(set(hist.mark[mk.isna()])))
        records = np.array([mk.to_numpy(int),z,who,(cut-hist.sec.to_numpy())/900],dtype=np.float32).T
        sequences.append(records)
        fut = g.iloc[np.searchsorted(sec,cut):np.searchsorted(sec,cut+900)]
        fut = fut[fut.team_id==team]
        who,z = encode(fut)
        tgt = who*9+z
        if not np.array_equal(np.bincount(tgt,minlength=108).reshape(12,9),p["y"][n]):
            raise ValueError(f"cannot reconcile M8 target marks at {mid}/{team}/{minute}")
        targets.append(tgt)
    batch = {}
    # Every selected event is kept. A non-identity sentinel represents an opponent.
    features = np.zeros((len(sequences),max([1]+[len(s) for s in sequences]),4),dtype=np.float32)
    features[:,:,0] = -1
    for i,s in enumerate(sequences):
        features[i,:len(s)] = s
    seen = np.asarray(p["recent"],float)
    seen_total = seen.sum(-1,keepdims=True)
    base = np.asarray(prior).clip(1e-12)
    share = base.sum(-1,keepdims=True)
    zprior = base/share
    empirical = (seen+12*zprior)/(seen_total+12)
    if p["roles"].dtype.kind in "USO":
        roles = np.vectorize(lambda r:{"GK":0,"DF":1,"MD":2,"FW":3}.get(str(r),4),otypes=[int])(p["roles"])
    else:
        roles = p["roles"].astype(int).clip(0,5)
    lane_inputs,_,_=core.training_columns(p)
    actor_live=core.live_actor(p,cfg,p["active"].astype(bool))[2]
    candidate = np.concatenate([np.log(zprior),np.log(empirical),np.log(share),np.log1p(seen_total),
                                np.log1p(np.asarray(p["history_counts"]).sum(-1,keepdims=True)),
                                np.eye(6)[roles],lane_inputs.reshape(len(p["y"]),12,-1),
                                np.log(actor_live.clip(1e-12))[:,:,None]],axis=2)
    for k,x in {"records":features,"candidate":candidate,"prior":base,"active":p["active"],
                "y":p["y"],"empirical":empirical,"zprior":zprior,"seen":seen}.items():
        batch[k]=torch.as_tensor(x, dtype=torch.bool if k=="active" else torch.float32)
    return p,original,batch,targets


class SeqWindow(nn.Module):
    """Seq2Event sine-position Transformer plus a shared candidate-conditioned window head."""
    def __init__(self, candidate_dim):
        super().__init__()
        width=24
        self.mark=nn.Embedding(10,6)
        self.zone=nn.Embedding(9,5)
        self.who=nn.Linear(candidate_dim,8)
        self.input=nn.Linear(6+5+8+2, width)
        layer=nn.TransformerEncoderLayer(width,3,48,0.1,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Linear(2*width+candidate_dim,32),nn.GELU(),nn.Linear(32,10))
        self.weight=nn.Parameter(torch.tensor(1.))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight,std=0.005)

    def forward(self,b):
        r,c=b["records"],b["candidate"]
        valid=r[:,:,0]>=0
        length=max(1,int(valid.sum(1).max()))
        r,valid=r[:,:length],valid[:,:length]
        who=r[:,:,2].long()
        own=(who<12) & valid
        query=self.who(c)
        own_features=query.gather(1,who.clamp(0,11).unsqueeze(-1).expand(-1,-1,query.shape[-1]))*own[:,:,None]
        x=self.input(torch.cat([self.mark(r[:,:,0].long().clamp_min(0)),self.zone(r[:,:,1].long()),
                                own_features,own[:,:,None].float(),r[:,:,3:4]],-1))
        phase=torch.arange(length,device=x.device)[:,None]*torch.exp(
            -torch.arange(0,x.shape[-1],2,device=x.device)*np.log(10000)/x.shape[-1])
        x=x+torch.stack((phase.sin(),phase.cos()),dim=-1).flatten(1)
        safe=valid.clone()
        safe[:,0]=True
        states=self.encoder(x,src_key_padding_mask=~safe)*valid[:,:,None]
        context=states[torch.arange(len(x),device=x.device),valid.sum(1).clamp_min(1)-1]
        membership=F.one_hot(who.clamp(0,12),13)[:,:,:12].float()*valid[:,:,None]
        personal=(membership.transpose(1,2)@states)/membership.sum(1).clamp_min(1)[:,:,None]
        change=self.head(torch.cat([context[:,None].expand_as(personal),personal,c],-1))
        row=b["prior"].sum(-1).log()+change[:,:,0]
        cond=b["zprior"].log()+self.weight*(b["empirical"].log()-b["zprior"].log())+change[:,:,1:]
        return F.log_softmax(row.masked_fill(~b["active"],-1e9),-1)[:,:,None]+F.log_softmax(cond,-1)


def loss(logp,y):
    return -(logp*y).sum()/y.sum().clamp_min(1)


def evaluate(model,batch,device):
    model.eval()
    scores=[]
    with torch.no_grad():
        for a in range(0,len(batch["y"]),32):
            b={k:x[a:a+32].to(device) for k,x in batch.items()}
            scores.append(model(b).exp().cpu().numpy())
    return np.concatenate(scores)


def fit_model(b,t,v,device,epochs,select):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    model=SeqWindow(b["candidate"].shape[-1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.01)
    train=np.flatnonzero(t)
    val={k:x[v] for k,x in b.items()}
    curve={}
    for epoch in range(1,epochs+1):
        model.train()
        order=rng.permutation(train)
        for i in range(0,len(order),32):
            ix=order[i:i+32]
            sub={k:x[ix].to(device) for k,x in b.items()}
            opt.zero_grad(set_to_none=True)
            loss(model(sub),sub["y"]).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        if select and epoch in EPOCHS:
            prob=evaluate(model,val,device).clip(1e-30)
            y=val["y"].numpy()
            curve[epoch]=float(-(y*np.log(prob)).sum()/y.sum())
            print("M7 checkpoint",epoch,curve[epoch],flush=True)
    return model,curve


def count_features(b):
    n=b["seen"].sum((1,2)).numpy()
    return np.stack([np.ones(len(n)),np.log1p(n)-4.3],1)


def fit_rollout(b,targets,idx):
    transitions=np.ones((9,9))
    repeats=0
    pairs=0
    actor_expected=0.
    prior=b["prior"].numpy()
    for i in np.flatnonzero(idx):
        t=targets[i]
        np.add.at(transitions,(t[:-1]%9,t[1:]%9),1)
        same=((t[:-1]//9)==(t[1:]//9)).sum()
        repeats+=same
        pairs+=max(0,len(t)-1)
        actor_expected+=(prior[i].sum(1)**2).sum()*max(0,len(t)-1)
    p=(repeats+.5)/(pairs+1)
    p0=(actor_expected+.5)/(pairs+1)
    boost=(p/(1-p))/(p0/(1-p0))
    ztrans=(transitions/transitions.sum(1,keepdims=True))/(transitions.sum(0)/transitions.sum())[None,:]
    x=count_features(b)[idx]
    y=b["y"].sum((1,2)).numpy()[idx]
    def objective(beta):
        mu=np.exp(x@beta[:2])
        r=np.exp(beta[2])
        ll=gammaln(y+r)-gammaln(r)-gammaln(y+1)+r*np.log(r/(r+mu))+y*np.log(mu/(mu+r))
        return -ll.mean()
    fit=minimize(objective,[np.log(y.mean()),0,3],method="L-BFGS-B",bounds=[(1,7),(-3,3),(-2,10)])
    if not fit.success:
        raise RuntimeError(fit.message)
    return {"zone_ratio":ztrans.tolist(),"repeat_ratio":float(boost),"count":fit.x.tolist()}


def rollout(anchor,b,pars,strength):
    beta=np.asarray(pars["count"])
    means=np.exp(count_features(b)@beta[:2])
    shape=np.exp(beta[2])
    ratio=np.asarray(pars["zone_ratio"])**strength
    equal=pars["repeat_ratio"]**strength-1
    output=np.zeros_like(anchor,dtype=float)
    records=b["records"].numpy()
    # Sum marginal increments over the independently predicted negative-binomial horizon.
    for st in range(0,len(anchor),128):
        end=st+128
        base=anchor[st:end].astype(float)
        mu=means[st:end]
        success=shape/(shape+mu)
        max_n=int(nbinom.ppf(0.99999,shape,success).max())
        surv=nbinom.sf(np.arange(max_n)[:,None],shape,success[None,:])
        base_z=base.sum(1)
        den=(base_z@ratio.T)[:,None,:]+equal*(base@ratio.T)
        hist=records[st:end]
        prev=np.zeros_like(base)
        for j,r in enumerate(hist):
            own=r[(r[:,0]>=0)&(r[:,2]<12)]
            if len(own):
                prev[j,int(own[-1,2]),int(own[-1,1])]=1
        empty=prev.sum((1,2))==0
        for n in range(max_n):
            u=prev/den.clip(1e-30)
            nxt=base*((u.sum(1)@ratio)[:,None,:]+equal*(u@ratio))
            if n==0:
                nxt[empty]=base[empty]
            prev=nxt
            output[st:end]+=surv[n,:,None,None]*prev
    output/=output.sum((1,2),keepdims=True)
    return output


def merge_batches(batches):
    length=max(b["records"].shape[1] for b in batches)
    blocks=[]
    for b in batches:
        r=b["records"]
        padded=torch.zeros(len(r),length,4)
        padded[:,:,0]=-1
        padded[:,:r.shape[1]]=r
        blocks.append({**b,"records":padded})
    return {k:torch.cat([b[k] for b in blocks]) for k in blocks[0]}


def train(source,device):
    import core
    cfg=core.config(source)
    batches,targets,tr,va=[],[],[],[]
    for league,path in [("eng", ROOT/"data"/("wy_eng" if source=="wys" else "sb_eng"))]:
        panel,original,b,rows=build(path,"fit",league,cfg)
        full=core.load_panel(path/"panel.npz")
        t,v,_=core.calibration_masks(full,league)
        batches.append(b);targets.extend(rows);tr.extend(t[original]);va.extend(v[original])
    b=merge_batches(batches)
    t,v=np.asarray(tr),np.asarray(va)
    model,curve=fit_model(b,t,v,device,max(EPOCHS),True)
    selected=min(curve,key=lambda epoch:(curve[epoch],epoch))
    # Select rollout transition strength on predictions from the selected training duration.
    model,_=fit_model(b,t,v,device,selected,False)
    pars=fit_rollout(b,targets,t)
    valid={k:x[v] for k,x in b.items()}
    anchor=evaluate(model,valid,device)
    scores={}
    for strength in (0.25,0.5,0.75,1.):
        q=rollout(anchor,valid,pars,strength)
        y=valid["y"].numpy()
        scores[strength]=float(-(y*np.log(q.clip(1e-30))).sum()/y.sum())
    strength=min(scores,key=lambda s:(scores[s],s))
    final,_=fit_model(b,t|v,v,device,selected,False)
    pars=fit_rollout(b,targets,t|v)
    folder=ROOT/"models"/source
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(final.state_dict(),folder/"sequence.pt")
    (folder/"sequence.json").write_text(json.dumps({"seed":SEED,"epochs":selected,"validation_nll":curve,
          "M8_strength":strength,"M8_validation_nll":scores,"M8_params":pars,
          "candidate_dim":b["candidate"].shape[-1],"training_windows":int((t|v).sum())},indent=2))


def score(source,stage,device):
    import core
    if stage=="confirm" and not (ROOT/"FROZEN.json").is_file():
        raise ValueError("Confirmation requires the frozen protocol")
    cfg=core.config(source)
    params=ROOT/"models"/source
    opts=json.loads((params/"sequence.json").read_text())
    model=SeqWindow(opts["candidate_dim"]).to(device)
    model.load_state_dict(torch.load(params/"sequence.pt",map_location=device,weights_only=True))
    folder=ROOT/"results"/stage/source
    folder.mkdir(parents=True,exist_ok=True)
    frames=[]
    for league,path in source_dirs(source,stage):
        p,idx,b,_=build(path,stage,league,cfg)
        anchor=evaluate(model,b,device)
        pred={"M7":anchor,"M8":rollout(anchor,b,opts["M8_params"],opts["M8_strength"])}
        for q in pred.values():
            np.testing.assert_allclose(q.sum((1,2)),1,atol=1e-5)
        np.savez_compressed(folder/f"sequence_probs_{league}.npz",index=idx,**pred)
        frames.append(core.score_rows(p,{k:v.astype(float) for k,v in pred.items()},league))
    pd.concat(frames,ignore_index=True).to_parquet(folder/"sequence_windows.parquet",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["train","dev","confirm"])
    p.add_argument("source",choices=["wys","sb"])
    p.add_argument("--device",default="cpu")
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    if a.stage=="train":
        train(a.source,a.device)
    else:
        score(a.source,a.stage,a.device)

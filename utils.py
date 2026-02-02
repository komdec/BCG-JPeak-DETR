import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch.nn as nn
from scipy.signal import butter, filtfilt, find_peaks
from scipy.optimize import linear_sum_assignment

def count_params(m: nn.Module):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def zscore_meanstd(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    m = float(np.mean(x))
    s = float(np.std(x))
    return (x - m) / (s + eps)

def bandpass_1d(x, fs, low=5.0, high=20.0, order=3):
    
    nyq = 0.5 * fs
    lowc = low / nyq
    highc = high / nyq
    b, a = butter(order, [lowc, highc], btype="band")
    return filtfilt(b, a, x).astype(np.float32)


def detect_rpeaks_ecg(ecg_1d, fs, min_rr_ms=300, prom_k=0.8):
    x = ecg_1d.astype(np.float32)
    xf = bandpass_1d(x, fs=fs, low=5.0, high=20.0, order=3)
    
    env = xf * xf

    
    min_dist = max(1, int((min_rr_ms / 1000.0) * fs))

    
    
    thr = prom_k * float(np.std(env) + 1e-8)

    peaks, props = find_peaks(env, distance=min_dist, prominence=thr)
    
    
    return peaks.astype(np.int32).tolist()


def detect_rpeaks_ecgs(ecg_2d, fs, min_rr_ms=300, prom_k=0.8):
    peaks_2d = []
    for ecg_1d in (ecg_2d):
        peaks = detect_rpeaks_ecg(ecg_1d, fs, min_rr_ms=min_rr_ms, prom_k=prom_k)
        peaks = np.asarray(peaks, dtype=np.int32).tolist()
        peaks_2d.append(peaks)
        
    return peaks_2d

def TemporalPeakSuppression(pred_seq, Neighborhood_ms=600,seq_minute=0.5,pred_boarder = 0.3):
    
    new_label = []
    threshold = int(seq_minute*60*1000/Neighborhood_ms)
    boarder_up_idx = np.where(pred_seq>pred_boarder)[0]
    i = 0
    while (i < len(boarder_up_idx)-1):
        diff = boarder_up_idx[i+1]-boarder_up_idx[i]-threshold
        if diff>0:
            label_i = boarder_up_idx[i]
            
            i += 1
        else:
            j = i+1
            delta_i = 0
            while j < len(boarder_up_idx):             
                if (boarder_up_idx[j]-boarder_up_idx[i]-threshold) <= 0:
                    if pred_seq[boarder_up_idx[i]] > pred_seq[boarder_up_idx[j]]:
                        label_i = (boarder_up_idx[i])
                        delta_i += 1
                    else:
                        label_i = (boarder_up_idx[j])
                        delta_i += 1
                j += 1
            i = i + 1 + delta_i
        new_label.append(label_i)
    if i == len(boarder_up_idx)-1:
        if len(new_label)==0:
           new_label.append(boarder_up_idx[i]) 
        else:    
            diff = boarder_up_idx[i]-new_label[-1]-threshold
            if diff>0:
                new_label.append(boarder_up_idx[i])
    return(new_label)

def unet_predict_peaks(prob_1d_np):
    return np.array(TemporalPeakSuppression(prob_1d_np))

def unet_forward_and_loss(model, x, y, criterion):
    prob = model(x)  
    loss = criterion(prob, y)
    return loss, {"prob": prob}, prob

def build_targets_from_mask(y, T):
    B = y.shape[0]
    targets = []
    for b in range(B):
        idx = torch.where(y[b,0] > 0.5)[0]  
        if idx.numel() == 0:
            pts = torch.zeros((0,1), dtype=torch.float32, device=y.device)
        else:
            pts = (idx.float() / (T - 1)).unsqueeze(1)          
        targets.append({"points": pts})
    return targets

def prepare_dn_from_targets(
    model,
    targets,
    num_dn=20,
    noise_scale=0.02,
    label_noise=0.0,
    device="cuda",
):
    B = len(targets)
    d_model = model.detr.query_embed.embedding_dim

    dn_points = torch.zeros((B, num_dn, 1), device=device)         
    dn_labels = torch.zeros((B, num_dn), device=device, dtype=torch.long)
    dn_valid  = torch.zeros((B, num_dn), device=device, dtype=torch.bool)

    for b in range(B):
        pts = targets[b]["points"].squeeze(-1)  
        Ni = int(pts.numel())
        if Ni == 0:
            continue

        
        if "labels" in targets[b]:
            labs = targets[b]["labels"].to(device)  
        else:
            labs = torch.ones((Ni,), device=device, dtype=torch.long)

        
        rep = (num_dn + Ni - 1) // Ni
        pts_rep = pts.repeat(rep)[:num_dn]      
        labs_rep = labs.repeat(rep)[:num_dn]    

        
        noise = (torch.rand_like(pts_rep) * 2 - 1.0) * noise_scale
        pts_noisy = (pts_rep + noise).clamp(0.0, 1.0)

        
        if label_noise > 0:
            flip = torch.rand_like(labs_rep.float()) < label_noise
            labs_rep = labs_rep.clone()
            labs_rep[flip] = 0

        dn_points[b, :, 0] = pts_noisy
        dn_labels[b, :] = labs_rep
        dn_valid[b, :] = True

    
    if hasattr(model, "dn_point_embed"):
        dn_query_embed = model.dn_point_embed(dn_points)  
    else:
        
        p = dn_points.squeeze(-1)  
        emb = torch.stack(
            [p, p**2, torch.sin(2*3.14159*p), torch.cos(2*3.14159*p)],
            dim=-1
        )  
        if d_model > 4:
            dn_query_embed = F.pad(emb, (0, d_model - 4))
        else:
            dn_query_embed = emb[..., :d_model]

    dn_meta = {
        "num_dn": num_dn,
        "valid": dn_valid,                      
        "tgt_points": dn_points.squeeze(-1),    
        "tgt_labels": dn_labels,                
    }

    
    K = model.num_queries
    L = num_dn + K
    tgt_mask = torch.zeros((L, L), device=device, dtype=torch.bool)
    tgt_mask[:num_dn, num_dn:] = True
    tgt_mask[num_dn:, :num_dn] = True

    return dn_query_embed, dn_meta, tgt_mask

def flops_conv1d(m: nn.Conv1d, x, y):
    # x[0]: [B,Cin,Lin], y: [B,Cout,Lout]
    x = x[0]
    B, Cin, Lin = x.shape
    _, Cout, Lout = y.shape
    k = m.kernel_size[0]
    groups = m.groups
    # MACs per output = (Cin/groups)*k
    macs = B * Cout * Lout * (Cin // groups) * k
    # FLOPs ~ 2*MACs (mul+add)
    return 2 * macs

def flops_deconv1d(m: nn.ConvTranspose1d, x, y):
    # approximate similarly
    x = x[0]
    B, Cin, Lin = x.shape
    _, Cout, Lout = y.shape
    k = m.kernel_size[0]
    groups = m.groups
    macs = B * Cout * Lout * (Cin // groups) * k
    return 2 * macs

def flops_linear(m: nn.Linear, x, y):
    x = x[0]
    # x: [*, in]
    in_f = m.in_features
    out_f = m.out_features
    n = x.numel() // in_f
    macs = n * in_f * out_f
    return 2 * macs

def count_flops_params_torch(model: nn.Module, x: torch.Tensor):
    model = model.eval()
    flops = {"total": 0}
    handles = []

    def register(m):
        if isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(lambda m, x, y: flops.__setitem__("total", flops["total"] + flops_conv1d(m, x, y))))
        elif isinstance(m, nn.ConvTranspose1d):
            handles.append(m.register_forward_hook(lambda m, x, y: flops.__setitem__("total", flops["total"] + flops_deconv1d(m, x, y))))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(lambda m, x, y: flops.__setitem__("total", flops["total"] + flops_linear(m, x, y))))

    model.apply(register)

    with torch.no_grad():
        _ = model(x)

    for h in handles:
        h.remove()

    params = sum(p.numel() for p in model.parameters())
    return flops["total"], params

def transformer_flops_detr1d(num_down, K, d=128, ff=256, num_enc=2, num_dec=2):
    T = 4000
    Tp = (T + (2**num_down - 1)) // (2**num_down)
    def proj_flops(L, in_dim, out_dim):
        return 2 * (L * in_dim * out_dim)

    def self_attn_flops(L):
        fl = proj_flops(L, d, d) * 3 + proj_flops(L, d, d)
        fl += 2 * (L * L * d)
        fl += 2 * (L * L * d)
        return fl

    def cross_attn_flops(Lq, Lk):
        fl = proj_flops(Lq, d, d) + proj_flops(Lk, d, d) * 2 + proj_flops(Lq, d, d)
        fl += 2 * (Lq * Lk * d)
        fl += 2 * (Lq * Lk * d)
        return fl

    def ffn_flops(L):
        return proj_flops(L, d, ff) + proj_flops(L, ff, d)

    enc_layer = self_attn_flops(Tp) + ffn_flops(Tp)
    dec_layer = self_attn_flops(K) + cross_attn_flops(K, Tp) + ffn_flops(K)

    return num_enc * enc_layer + num_dec * dec_layer

def peak_metrics(label_seq, pred_seq, error, fs=133):
    label_seq = np.asarray(label_seq)
    pred_seq  = np.asarray(pred_seq)

    TP, FP, FN = 0, 0, 0
    matched_pred = set()

    abs_errors = []

    for gt in label_seq:
        d = np.abs(pred_seq - gt)
        if len(d) > 0 and d.min() <= error:
            TP += 1
            j = np.argmin(d)
            matched_pred.add(j)
            abs_errors.append(d[j])
        else:
            FN += 1

    FP = len(pred_seq) - len(matched_pred)

    
    precision = TP / (TP + FP + 1e-8)
    recall    = TP / (TP + FN + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    mae = np.mean(abs_errors) if abs_errors else np.nan
    med = np.median(abs_errors) if abs_errors else np.nan
    if fs is not None:
        mae_ms = mae / fs * 1000
        med_ms = med / fs * 1000
    else:
        mae_ms, med_ms = None, None

    
    rr_err = np.nan
    if len(label_seq) > 1 and len(pred_seq) > 1:
        rr_gt = np.diff(label_seq)
        rr_pd = np.diff(pred_seq)
        L = min(len(rr_gt), len(rr_pd))
        rr_err = np.mean(np.abs(rr_gt[:L] - rr_pd[:L]))

    card_err = abs(len(pred_seq) - len(label_seq))
    return {
        "F1": f1,
        "P": precision,
        "R": recall,
        "MAE": mae,
        "MedianAE": med,
        "MAE_ms": mae_ms,
        "MedianAE_ms": med_ms,
        "RR_err": rr_err,
        "CardErr": card_err,
        "TP": TP,
        "FP": FP,
        "FN": FN,
    }

def finalize_metrics(acc):
    def _mean(x): 
        return float(np.nanmean(x)) if len(x) else 0.0
    return (_mean(acc["F1"]), _mean(acc["P"]), _mean(acc["R"]),
            _mean(acc["MAE"]), _mean(acc["RRerr"]), _mean(acc["CardErr"]))

def finalize_metrics_sub(acc_sub):
    def _mean(x): 
        return float(np.nanmean(x)) if len(x) else 0.0
    mean_sub = []
    for i in range(len(acc_sub)):
        acc = acc_sub[i]
        mean_sub.append([_mean(acc["F1"]), _mean(acc["P"]), _mean(acc["R"]),_mean(acc["MAE"]), _mean(acc["RRerr"]), _mean(acc["CardErr"])])
    return mean_sub
        
def detr_forward_and_loss_eval(
    model, x, y, T, criterion, device,
    w_heat=2.0, pos_weight_val=20.0
):
    outputs = model(x)
    targets = build_targets_from_mask(y, T)
    loss_set, _ = criterion(outputs, targets)

    heat_logits = outputs["heat_logits"]  
    pos_weight = torch.tensor([pos_weight_val], device=device)
    loss_heat = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)(heat_logits, y)

    loss = loss_set + w_heat * loss_heat
    return loss, outputs

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class SetCriterion1D(nn.Module):
    def __init__(self, matcher, no_object_weight=0.1, lambda_cls=1.0, lambda_point=15.0):
        super().__init__()
        self.matcher = matcher
        self.lambda_cls = lambda_cls
        self.lambda_point = lambda_point
        self.register_buffer("ce_weight", torch.tensor([1.0, 1.0], dtype=torch.float))
        self.no_object_weight = no_object_weight

    def forward(self, outputs, targets):
        pred_logits = outputs["pred_logits"]
        pred_points = outputs["pred_points"]
        B, K, _ = pred_logits.shape
        device = pred_logits.device

        indices = self.matcher(outputs, targets)

        tgt_classes = torch.zeros((B, K), dtype=torch.long, device=device)  
        for b, (idx_p, idx_t) in enumerate(indices):
            if idx_p.numel() > 0:
                tgt_classes[b, idx_p.to(device)] = 1

        weight = torch.ones(2, device=device)
        weight[0] = self.no_object_weight  
        loss_cls = F.cross_entropy(pred_logits.transpose(1,2), tgt_classes, weight=weight)

        loss_point = pred_points.new_tensor(0.0)
        n_match = 0
        for b, (idx_p, idx_t) in enumerate(indices):
            if idx_p.numel() == 0:
                continue
            idx_p = idx_p.to(device)
            idx_t = idx_t.to(device)
            src_pts = pred_points[b, idx_p, :]                  
            tgt_pts = targets[b]["points"][idx_t, :].to(device) 
            loss_point = loss_point + F.l1_loss(src_pts, tgt_pts, reduction="sum")
            n_match += idx_p.numel()

        if n_match > 0:
            loss_point = loss_point / n_match

        loss = self.lambda_cls * loss_cls + self.lambda_point * loss_point
        return loss, {"loss_cls": float(loss_cls.item()), "loss_point": float(loss_point.item())}
    
def plot_losses(loss_list, name_list, out_path: str):
    plt.figure(figsize=(7, 4))
    assert len(loss_list) == len(name_list)
    for i in range(len(loss_list)):
        loss_i = loss_list[i]
        name_i = name_list[i]
        plt.plot(np.arange(1, len(loss_i) + 1), loss_i, label=name_i)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


class HungarianMatcher1D(nn.Module):
    def __init__(self, cost_class=1.0, cost_point=5.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_point = cost_point

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, K, _ = outputs["pred_logits"].shape
        out_prob = outputs["pred_logits"].softmax(-1)[:, :, 1]   # [B,K] prob peak
        out_pts  = outputs["pred_points"].squeeze(-1)            # [B,K]

        indices = []
        for b in range(bs):
            tgt_pts = targets[b]["points"].squeeze(-1)           # [Ni]
            Ni = tgt_pts.numel()
            if Ni == 0:
                indices.append((torch.empty(0, dtype=torch.int64),
                                torch.empty(0, dtype=torch.int64)))
                continue

            # cost: [K, Ni]
            cost_class = -out_prob[b].unsqueeze(1).repeat(1, Ni)          # bigger prob -> lower cost
            cost_point = torch.cdist(out_pts[b].unsqueeze(1), tgt_pts.unsqueeze(1), p=1)  # [K,Ni]

            C = self.cost_class * cost_class + self.cost_point * cost_point
            C = C.detach().cpu().numpy()

            row_ind, col_ind = linear_sum_assignment(C)
            indices.append((torch.as_tensor(row_ind, dtype=torch.int64),
                            torch.as_tensor(col_ind, dtype=torch.int64)))
        return indices


def _dedup_sorted(indices, tol=10):
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size <= 1:
        return indices
    indices = np.sort(indices)
    keep = [int(indices[0])]
    for t in indices[1:]:
        if abs(int(t) - keep[-1]) > tol:
            keep.append(int(t))
    return np.array(keep, dtype=np.int64)

def refine_with_heatmap(pred_seq, heat_1d, win=20):
    T = heat_1d.shape[0]
    refined = []
    for t in pred_seq:
        l = max(0, t - win)
        r = min(T, t + win + 1)
        t2 = l + int(np.argmax(heat_1d[l:r]))
        refined.append(t2)
    return np.array(refined, dtype=np.int64)

def _smooth_ma(x, w=9):
    if w is None or w <= 1:
        return x.astype(np.float32)
    x = np.asarray(x, dtype=np.float32)
    k = np.ones(int(w), dtype=np.float32) / float(w)
    return np.convolve(x, k, mode="same")

def _find_peaks_by_grad(x, peak_type="max"):
    x = np.asarray(x, dtype=np.float32)
    dx = np.diff(x)  

    
    s = np.sign(dx)

    
    
    s_ff = s.copy()
    for i in range(1, len(s_ff)):
        if s_ff[i] == 0:
            s_ff[i] = s_ff[i-1]
    s_bb = s_ff.copy()
    for i in range(len(s_bb)-2, -1, -1):
        if s_bb[i] == 0:
            s_bb[i] = s_bb[i+1]
    s = s_bb

    
    if peak_type == "max":
        
        idx = np.where((s[:-1] > 0) & (s[1:] < 0))[0] + 1
    elif peak_type == "min":
        idx = np.where((s[:-1] < 0) & (s[1:] > 0))[0] + 1
    else:
        raise ValueError("peak_type must be 'max' or 'min'")
    return idx.astype(np.int64)


def snap_by_gradient(
    pred_seq,
    x_1d,
    win=30,
    smooth_w=9,
    peak_type="both",         
    max_shift=None,           
    tol=10,
    score_mode="prominence",  
):
    pred_seq = np.asarray(pred_seq, dtype=np.int64)
    if pred_seq.size == 0:
        return pred_seq

    x = np.asarray(x_1d, dtype=np.float32)
    T = x.shape[0]
    xs = _smooth_ma(x, w=smooth_w)

    
    peaks_max = _find_peaks_by_grad(xs, "max")
    peaks_min = _find_peaks_by_grad(xs, "min")

    def peak_score(idx):
        idx = int(idx)
        if score_mode == "abs_value":
            return float(abs(xs[idx]))
        
        l = max(0, idx - win)
        r = min(T, idx + win + 1)
        local = xs[l:r]
        if local.size < 3:
            return float(abs(xs[idx]))
        base = float(np.median(local))
        return float(abs(xs[idx] - base))

    out = []
    for p in pred_seq:
        p = int(p)
        l = max(0, p - win)
        r = min(T, p + win + 1)

        cand = []
        if peak_type in ("max", "both"):
            c = peaks_max[(peaks_max >= l) & (peaks_max < r)]
            cand.append(c)
        if peak_type in ("min", "both"):
            c = peaks_min[(peaks_min >= l) & (peaks_min < r)]
            cand.append(c)

        if len(cand) == 0:
            out.append(p)
            continue
        cand = np.concatenate(cand) if len(cand) > 1 else cand[0]
        if cand.size == 0:
            out.append(p)
            continue

        
        d = np.abs(cand - p)
        dmin = d.min()
        near = cand[d == dmin]
        if near.size == 1:
            best = int(near[0])
        else:
            
            scores = np.array([peak_score(t) for t in near], dtype=np.float32)
            best = int(near[int(scores.argmax())])

        if max_shift is not None and abs(best - p) > int(max_shift):
            best = p

        out.append(best)

    out = np.array(out, dtype=np.int64)
    out = _dedup_sorted(out, tol=tol)
    return out

def dedup_by_tolerance(pred_idx_np, pred_prob_np, tol):
    order = np.argsort(-pred_prob_np)
    keep = []
    for k in order:
        t = pred_idx_np[k]
        if all(abs(t - pred_idx_np[j]) > tol for j in keep):
            keep.append(k)
    return pred_idx_np[keep]

def detr_predict_peaks_from_outputs(
    outputs, i, T,
    thr=0.5, top_k_min=5,
    use_dedup=True, error=10,
    refine_with_heat=True, refine_win=20,
):
    prob = outputs["pred_logits"].softmax(-1)[..., 1]  
    pts  = outputs["pred_points"].squeeze(-1)          
    prob_i = prob[i]
    pts_i  = pts[i]
    K = prob_i.shape[0]

    keep = prob_i > thr
    if int(keep.sum().item()) == 0:
        k_min = min(top_k_min, K)
        _, topi = torch.topk(prob_i, k=k_min, largest=True)
        pred_pos = pts_i[topi]
        pred_prob_sel = prob_i[topi]
    else:
        pred_pos = pts_i[keep]
        pred_prob_sel = prob_i[keep]

    pred_idx = torch.clamp((pred_pos * (T - 1)).round().long(), 0, T - 1)
    pred_idx_np = pred_idx.detach().cpu().numpy()
    pred_prob_np = pred_prob_sel.detach().cpu().numpy()

    
    if use_dedup and pred_idx_np.size > 1:
        pred_seq = dedup_by_tolerance(pred_idx_np, pred_prob_np, tol=error)
    else:
        pred_seq = pred_idx_np

    
    if refine_with_heat:
        
        
        if "heatmap" in outputs:
            heat_1d = outputs["heatmap"][i, 0].detach().cpu().numpy()
        else:
            heat_1d = torch.sigmoid(outputs["heat_logits"][i, 0]).detach().cpu().numpy()
        pred_seq = refine_with_heatmap(pred_seq, heat_1d, win=refine_win)
    
    if use_dedup and pred_seq.size > 1:
        pred_seq = np.unique(pred_seq)
        pred_seq = np.sort(pred_seq)
        keep2 = [pred_seq[0]]
        for t in pred_seq[1:]:
            if abs(t - keep2[-1]) > error:
                keep2.append(t)
        pred_seq = np.array(keep2, dtype=np.int64)

    return pred_seq

def metrics_update_from_sequences(label_seq, pred_seq, acc, error=10):
    m = peak_metrics(label_seq, pred_seq, error=error)
    acc["F1"].append(m["F1"])
    acc["P"].append(m["P"])
    acc["R"].append(m["R"])
    acc["MAE"].append(m["MAE_ms"])
    acc["RRerr"].append(m["RR_err"])
    acc["CardErr"].append(m["CardErr"])

def detr_forward_and_loss_train(
    model, x, y, T, criterion, device,
    num_dn=20, noise_scale=0.02, label_noise=0.0,
    w_heat=2.0, pos_weight_val=20.0, lambda_dn_point=5.0,
):

    targets = build_targets_from_mask(y, T)

    dn_query_embed, dn_meta, tgt_mask = prepare_dn_from_targets(
        model, targets,
        num_dn=num_dn,
        noise_scale=noise_scale,
        label_noise=label_noise,
        device=device,
    )

    outputs_all = model(x, dn_query_embed=dn_query_embed, tgt_mask=tgt_mask)

    D = dn_meta["num_dn"]
    pred_logits_all = outputs_all["pred_logits"]  
    pred_points_all = outputs_all["pred_points"]  

    dn_logits = pred_logits_all[:, :D, :]         
    dn_points = pred_points_all[:, :D, :]         
    out_logits = pred_logits_all[:, D:, :]        
    out_points = pred_points_all[:, D:, :]        

    outputs_main = {"pred_logits": out_logits, "pred_points": out_points}

    
    loss_set, _ = criterion(outputs_main, targets)

    
    valid = dn_meta["valid"]               
    tgt_labels = dn_meta["tgt_labels"]     
    tgt_points = dn_meta["tgt_points"]     

    dn_logits_flat = dn_logits[valid]                
    tgt_labels_flat = tgt_labels[valid]              
    loss_dn_cls = F.cross_entropy(dn_logits_flat, tgt_labels_flat)

    pos = valid & (tgt_labels == 1)
    if pos.any():
        dn_points_pos = dn_points[pos].squeeze(-1)   
        tgt_points_pos = tgt_points[pos]             
        loss_dn_point = F.l1_loss(dn_points_pos, tgt_points_pos)
    else:
        loss_dn_point = torch.tensor(0.0, device=device)

    loss_dn = loss_dn_cls + lambda_dn_point * loss_dn_point

    
    heat_logits = outputs_all["heat_logits"]  
    pos_weight = torch.tensor([pos_weight_val], device=device)
    loss_heat = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)(heat_logits, y)

    
    loss = loss_set + loss_dn + w_heat * loss_heat
    return loss, outputs_all
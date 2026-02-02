import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from dataset import BcgEpochDataset
from model import SharedConvBackbone1D, DETRSharedModel, UNetSharedModel
from utils import *
from configs import DataConfig
from fvcore.nn import FlopCountAnalysis, parameter_count_table

def profile_flops_params(model, input_shape=(1, 1, 7680), device="cuda"):
    model = model.to(device).eval()
    x = torch.randn(*input_shape, device=device)

    with torch.no_grad():
        try:
            flops = FlopCountAnalysis(model, x).total()
        except Exception as e:
            raise RuntimeError(
                f"FLOPs analysis failed. Consider wrapping model forward to return a Tensor only. Error: {e}"
            )

    params = sum(p.numel() for p in model.parameters())

    flops_str = f"{flops/1e9:.3f} GFLOPs" if flops >= 1e9 else f"{flops/1e6:.3f} MFLOPs"
    params_str = f"{params/1e6:.3f} M" if params >= 1e6 else f"{params/1e3:.3f} K"

    return flops, params, flops_str, params_str

class ForwardTensorWrapper(torch.nn.Module):
    def __init__(self, model, key=None):
        super().__init__()
        self.model = model
        self.key = key  

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, dict):
            if self.key is None:
                return out["heatmap"]
            return out[self.key]
        return out
    
def metrics_sub(label_seq, pred_seq, meta_sub, acc_sub, error=10):
    assert meta_sub>0 and meta_sub<6
    m = peak_metrics(label_seq, pred_seq, error=error)
    acc_sub[meta_sub-1]["F1"].append(m["F1"])
    acc_sub[meta_sub-1]["P"].append(m["P"])
    acc_sub[meta_sub-1]["R"].append(m["R"])
    acc_sub[meta_sub-1]["MAE"].append(m["MAE_ms"])
    acc_sub[meta_sub-1]["RRerr"].append(m["RR_err"])
    acc_sub[meta_sub-1]["CardErr"].append(m["CardErr"])

@torch.no_grad()
def eval_epoch(
    model, dl, device,
    model_type="unet",
    error=10,
    thr=0.5, top_k_min=5, use_dedup=True, refine_win=20,
):
    model.eval()
    epoch_idx = 0
    acc = {"F1": [], "P": [], "R": [], "MAE": [], "RRerr": [], "CardErr": []}
    acc_sub = [{"F1": [], "P": [], "R": [], "MAE": [], "RRerr": [], "CardErr": []}
    for _ in range(5)]
    for x, y, ecg, ecg_y, _meta in dl:
        x = x.to(device)
        y = y.to(device)
        B = x.shape[0]
        outputs = model(x)
        y_np = y.detach().cpu().numpy()
        for i in range(B):
            label_seq = np.where(y_np[i, 0] == 1)[0]
            if model_type == "unet":
                outputs_np = outputs.detach().cpu().numpy()  # [B,1,T]
                pred_seq = unet_predict_peaks(outputs_np[i, 0])
            else:
                assert model_type == "detr"
                T = x.shape[-1]
                pred_seq = detr_predict_peaks_from_outputs(
                    outputs, i, T,
                    thr=thr, top_k_min=top_k_min,
                    use_dedup=use_dedup, error=error,
                    refine_with_heat=True, refine_win=refine_win
                )
            pred_seq = snap_by_gradient(pred_seq, x[i].detach().squeeze().cpu().numpy(), win=30, smooth_w=9, peak_type="max", max_shift=60, tol=error, score_mode="prominence")
            metrics_update_from_sequences(label_seq, pred_seq, acc, error=error)
            metrics_sub(label_seq, pred_seq, int(_meta['sub'][i].numpy()), acc_sub, error=error)
            epoch_idx += 1
    mean_f1, mean_P, mean_R, mean_MAE, mean_RRerr, mean_CardErr = finalize_metrics(acc)
    mean_sub = finalize_metrics_sub(acc_sub)
    return mean_f1, mean_P, mean_R, mean_MAE, mean_RRerr, mean_CardErr, mean_sub

def print_total_metrics(mean_sub, prt=True):
    mean_sub = np.array(mean_sub)
    mean_total = {"mean":0,"std":0}
    mean_total["mean"] = np.mean(mean_sub,0)
    mean_total["std"] = np.std(mean_sub,0)
    if prt:
        for i in range(mean_sub.shape[-1]):
            print(f"[Eval] metric-{i+1:02d}: mean:{mean_total['mean'][i]:.4f}, std:{mean_total['std'][i]:.4f}")
    return mean_total    


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--weights_dir", type=str, default="runs/train/")
    ap.add_argument("--model_type", type=str, default='unet')
    args = ap.parse_args()
    
    assert args.model_type in ['unet', 'detr']
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    dcfg = DataConfig()
    ds_all = BcgEpochDataset(
        root_data_dir=dcfg.data_dir,
        seg_len=dcfg.seg_len,
        fs=dcfg.fs,
        normalize="zscore",
        ret_ecg = True
    )

    split_file = np.load("split_subject_holdout.npz")
    test_idx = split_file['test_idx']
    dl_test = DataLoader(Subset(ds_all, test_idx),   batch_size=args.batch, shuffle=False)

    backbone_model = SharedConvBackbone1D(in_channels=1, hidden=128, num_down=4)
    if args.model_type == 'unet':
        model = UNetSharedModel(backbone_model, hidden=128, num_down=4).to(device)
        ckpt_path = os.path.join(args.weights_dir,'unet_train_final.pt')
        
    else:
        assert args.model_type == 'detr'
        model = DETRSharedModel(backbone_model, d_model=128, num_queries=64, 
                                nhead=8, num_encoder_layers=2, num_decoder_layers=2).to(device)
        ckpt_path = os.path.join(args.weights_dir,'detr_train_final.pt')
    ck = torch.load(ckpt_path, map_location="cpu",weights_only=True)
    sd = ck["model"] if "model" in ck else ck
    model.load_state_dict(sd, strict=False)
    
    print(f"Starting [{args.model_type}] training on {device}...")
    print(f"[params] Backbone_model params: {count_params(backbone_model)/1e6:.02f} M, Total params: {count_params(model)/1e6:.02f} M")
    x = torch.randn(1,1,dcfg.seg_len, device=device)
    conv_linear_flops, _ = count_flops_params_torch(model.to(device), x)
    f1, p, r, mae, RRerr, CardErr, mean_sub = eval_epoch(model, dl_test, device,model_type=args.model_type)
    tf_flops = 0
    if args.model_type=='detr':
        tf_flops = transformer_flops_detr1d(num_down=4, K=model.num_queries)
    total = conv_linear_flops + tf_flops
    print(f"[flops] Conv+Linear: {conv_linear_flops/1e9:0.2f} GFLOPs, Transformer: {tf_flops/1e9:0.2f} GFLOPs, Total:{total/1e9:0.2f} GFLOPs")
    for i in range(len(mean_sub)):
        print(f"[Eval] sub-{i+1:02d}, f1={mean_sub[i][0]:.4f} p={mean_sub[i][1]:.4f} r={mean_sub[i][2]:.4f}, mae={mean_sub[i][3]:.4f}, RRerr={mean_sub[i][4]:.4f}, CardErr={mean_sub[i][5]:.4f}")    
    mean_total = print_total_metrics(mean_sub)
    print(f"[Eval] sub(total), f1={f1:.4f} p={p:.4f} r={r:.4f}, mae={mae:.4f}, RRerr={RRerr:.4f}, CardErr={CardErr:.4f}")

if __name__ == "__main__":
    main()
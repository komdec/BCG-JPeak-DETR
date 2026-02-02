import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from dataset import BcgEpochDataset
from model import SharedConvBackbone1D, DETRSharedModel, UNetSharedModel
from utils import *
from configs import DataConfig

dcfg = DataConfig()

def train_one_epoch(
    model, dl, opt, scheduler, criterion, device,
    model_type="unet",
    dn_weight=1.0, num_dn=20, noise_scale=0.02, label_noise=0.0,
    w_heat=2.0, pos_weight_val=20.0, lambda_dn_point=5.0,
):
    model.train()
    total = 0.0
    n = 0

    for x, y, _meta in dl:
        x = x.to(device)  # [B,1,T]
        y = y.to(device)  # [B,1,T]
        T = x.shape[-1]

        if model_type == "unet":
            loss, _outputs, _prob = unet_forward_and_loss(model, x, y, criterion)
        else:
            assert model_type == "detr"
            loss, _outputs = detr_forward_and_loss_train(
                model, x, y, T, criterion, device,
                num_dn=num_dn, noise_scale=noise_scale, label_noise=label_noise,
                w_heat=w_heat, pos_weight_val=pos_weight_val, lambda_dn_point=lambda_dn_point,
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()

        total += float(loss.item())
        n += 1

    return total / max(1, n)

@torch.no_grad()
def eval_one_epoch(
    model, dl, criterion, device,
    model_type="unet",
    w_heat=2.0, pos_weight_val=20.0,
    error=10,
    thr=0.5, top_k_min=5, use_dedup=True, refine_win=20,
):
    model.eval()
    total = 0.0
    n = 0

    acc = {"F1": [], "P": [], "R": [], "MAE": [], "RRerr": [], "CardErr": []}

    for x, y, _meta in dl:
        x = x.to(device)
        y = y.to(device)
        B = x.shape[0]

        if model_type == "unet":
            loss, _outputs, prob = unet_forward_and_loss(model, x, y, criterion)
            total += float(loss.item())
            n += 1

            y_np = y.detach().cpu().numpy()
            prob_np = prob.detach().cpu().numpy()  # [B,1,T]
            for i in range(B):
                label_seq = np.where(y_np[i, 0] == 1)[0]
                pred_seq = unet_predict_peaks(prob_np[i, 0])
                metrics_update_from_sequences(label_seq, pred_seq, acc, error=error)

        else:
            assert model_type == "detr"
            T = x.shape[-1]
            loss, outputs = detr_forward_and_loss_eval(
                model, x, y, T, criterion, device,
                w_heat=w_heat, pos_weight_val=pos_weight_val
            )
            total += float(loss.item())
            n += 1

            y_np = y.detach().cpu().numpy()
            for i in range(B):
                label_seq = np.where(y_np[i, 0] == 1)[0]
                pred_seq = detr_predict_peaks_from_outputs(
                    outputs, i, T,
                    thr=thr, top_k_min=top_k_min,
                    use_dedup=use_dedup, error=error,
                    refine_with_heat=True, refine_win=refine_win
                )
                metrics_update_from_sequences(label_seq, pred_seq, acc, error=error)

    mean_f1, mean_P, mean_R, mean_MAE, mean_RRerr, mean_CardErr = finalize_metrics(acc)
    return total / max(n, 1), mean_f1, mean_P, mean_R, mean_MAE, mean_RRerr, mean_CardErr
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, default="runs/train/")
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--model_type", type=str, default='unet')
    ap.add_argument("--plot_test_curve", type=bool, default=False)
    
    args = ap.parse_args()
    
    seed_everything(args.seed)
    assert args.model_type in ['unet', 'detr']
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    ds_all = BcgEpochDataset(
        root_data_dir=dcfg.data_dir,
        seg_len=dcfg.seg_len,
        fs=dcfg.fs,
        normalize="zscore"
    )

    n = len(ds_all)
    idx = np.arange(n)
    rng = np.random.RandomState(args.seed)
    rng.shuffle(idx)
    n_test = int(n * args.test_ratio)
    test_idx, train_idx = idx[:n_test].tolist(), idx[n_test:].tolist()
    np.savez("split_subject_holdout.npz",
         train_idx=np.array(train_idx),
         test_idx=np.array(test_idx))
    
    dl_train = DataLoader(Subset(ds_all, train_idx), batch_size=args.batch, shuffle=True, drop_last=True)
    dl_test   = DataLoader(Subset(ds_all, test_idx),   batch_size=args.batch, shuffle=False)

    backbone_model = SharedConvBackbone1D(in_channels=1, hidden=128, num_down=4)
    if args.model_type == 'unet':
        model = UNetSharedModel(backbone_model, hidden=128, num_down=4).to(device)
        criterion = torch.nn.BCELoss()
    else:
        model = DETRSharedModel(backbone_model, d_model=128, num_queries=64, 
                                nhead=8, num_encoder_layers=2, num_decoder_layers=2).to(device)

        matcher = HungarianMatcher1D(cost_class=1.0, cost_point=15.0)
        criterion = SetCriterion1D(matcher=matcher, no_object_weight=0.02, 
                                   lambda_cls=1.0, lambda_point=15.0)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3e-4,
        steps_per_epoch=len(dl_train),
        epochs=args.epochs,
        pct_start=0.1,
        div_factor=10.0,
        final_div_factor=100.0
    )

    train_loss_list, test_loss_list, test_f1 = [], [], []
    print(f"Starting [{args.model_type}] training on {device}...")
    print(f"Backbone_model params: {count_params(backbone_model)/1e6:.02f} M, Total params: {count_params(model)/1e6:.02f} M")

    for ep in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, dl_train, opt, scheduler, criterion, device,model_type=args.model_type)
        train_loss_list.append(train_loss)
        if args.plot_test_curve:
            test_loss, f1, p, r, mae, RRerr, CardErr = eval_one_epoch(model, dl_test, criterion, device,model_type=args.model_type)
            test_loss_list.append(test_loss)
            test_f1.append(f1)
            print(f"[Epoch {ep:02d}] Loss: Train={train_loss:6f}, Test={test_loss:.6f}, eval(test) f1={f1:.4f} p={p:.4f} r={r:.4f}, mae={mae:.4f}, RRerr={RRerr:.4f}, CardErr={CardErr:.4f}")
        else:
            print(f"[Epoch {ep:02d}] Loss: Train={train_loss:6f}")

    ckpt_path = os.path.join(args.out_dir, f"{args.model_type}_train_final.pt")
    torch.save(model.state_dict(), ckpt_path)
    if args.plot_test_curve:
        plot_losses([train_loss_list, test_loss_list, test_f1],
                    ['train_loss','test_loss','test_f1'],
                    os.path.join(args.out_dir, f"{args.model_type}_losses.png"))
    else:
        plot_losses([train_loss_list],
                    ['train_loss'],
                    os.path.join(args.out_dir, f"{args.model_type}_losses.png"))
    print(f"Training complete. Model saved to {ckpt_path}")

if __name__ == "__main__":
    main()

import os
import glob
import math
import numpy as np
import torch
from torch.utils.data import Dataset
from utils import *

class BcgEpochDataset(Dataset):
    def __init__(
        self,
        root_data_dir: str,
        seg_len: int = 4000,
        fs: float = 250.0,
        normalize: str = "zscore",
        augment: bool = False,
        is_train: bool = True,
        
        bcg_label: str = "jpeak_mask_epochs.npy",
        max_peaks_per_seg: int = 50,   
        ret_ecg = False
    ):
        super().__init__()
        self.root = root_data_dir
        self.seg_len = seg_len
        self.fs = float(fs)
        self.normalize = normalize
        self.augment = augment
        self.is_train = is_train
        self.bcg_label = bcg_label
        self.max_peaks_per_seg = max_peaks_per_seg 
        
        self.epoch_dirs = sorted(glob.glob(os.path.join(self.root, "sub-*", "night-*", "epochs")))
        if not self.epoch_dirs:
            raise FileNotFoundError(f"No epochs dirs found under: {self.root}")

        self.index = []
        self.cache = {}  
        self.ret_ecg = ret_ecg

        
        for di, ed in enumerate(self.epoch_dirs):
            bcg_path = os.path.join(ed, "bcg_epochs.npy")
            if not os.path.exists(bcg_path):
                
                continue
            
            bcg_mmap = np.load(bcg_path, mmap_mode="r")
            N, T = bcg_mmap.shape
            if T < self.seg_len:
                continue 
                
            for i in range(N):
                self.index.append((di, i))

    def __len__(self):
        return len(self.index)

    def _load_dir(self, di: int):
        ed = self.epoch_dirs[di]
        if ed in self.cache:
            return self.cache[ed]
        bcg = np.load(os.path.join(ed, "bcg_epochs.npy"), mmap_mode="r")
        label_path = os.path.join(ed, self.bcg_label)
        label_data = np.load(label_path, mmap_mode="r")

        if self.ret_ecg:
            ecg_path = os.path.join(ed, "ecg_epochs.npy")
            bcg_peak = np.load(label_path, mmap_mode="r")
            ecg = np.load(ecg_path) 
            ecg_label = detect_rpeaks_ecgs(ecg, self.fs) 
            self.cache[ed] = (bcg, label_data, ecg, ecg_label)
        else:
            self.cache[ed] = (bcg, label_data)
        
        return self.cache[ed]

    def __getitem__(self, idx):
        di, ri = self.index[idx]
        if self.ret_ecg:
            bcg_data, label_source, ecg_data, ecg_label_source = self._load_dir(di)    
        else:
            bcg_data, label_source = self._load_dir(di)
        x = np.array(bcg_data[ri, : self.seg_len], dtype=np.float32)
        if self.normalize == "zscore":
            x = zscore_meanstd(x)
        x_t = torch.from_numpy(x).float().unsqueeze(0)  
        if self.ret_ecg:
            ecg_x = np.array(ecg_data[ri, : self.seg_len], dtype=np.float32)
            ecg_x_t = torch.from_numpy(ecg_x).float().unsqueeze(0)
            ecg_peaks = np.array(ecg_label_source[ri])
            ecg_peaks = ecg_peaks[ecg_peaks < self.seg_len]
            padded_ecg_peaks = np.full(self.max_peaks_per_seg, -1, dtype=np.int64)
            n_peaks = min(len(ecg_peaks), self.max_peaks_per_seg)
            padded_ecg_peaks[:n_peaks] = ecg_peaks[:n_peaks]
            
        
        
        
        y_heatmap = label_source[ri, : self.seg_len]
        
        
        
        y_t = torch.from_numpy(y_heatmap.copy()).float().unsqueeze(0) 

        dir = self.epoch_dirs[di]
        sub = int(os.path.basename(os.path.dirname(os.path.dirname(dir)))[-2:])
        if self.ret_ecg:
            return x_t, y_t,ecg_x_t,padded_ecg_peaks, {"dir": dir, "row": ri,"sub":sub}
        else:
            return x_t, y_t, {"dir": dir, "row": ri,"sub":sub}


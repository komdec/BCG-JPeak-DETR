from dataclasses import dataclass

@dataclass
class DataConfig:
    data_dir: str = r"../PillowBCG-ECG_JPeaks_v2/data"
    fs: int = 133
    seg_len: int = 4000
    normalize: str = "zscore"

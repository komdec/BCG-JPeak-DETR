
import torch, math
import torch.nn as nn
import torch.nn.functional as F

class SharedConvBackbone1D(nn.Module):
    def __init__(self, in_channels=1, hidden=128, num_down=4):
        super().__init__()
        self.in_channels = in_channels
        self.hidden = hidden
        self.num_down = num_down

        
        self.down_blocks = nn.ModuleList()
        c = in_channels
        for _ in range(num_down):
            self.down_blocks.append(nn.Sequential(
                nn.Conv1d(c, hidden, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
            ))
            c = hidden

        
        self.tail = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        
        skips = []
        for blk in self.down_blocks:
            x = blk(x)        
            skips.append(x)   

        feat = self.tail(x)   
        return {"feat": feat, "skips": skips}
class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        return F.relu(self.conv(x) + self.shortcut(x))

class UNetFromSharedBackbone1D(nn.Module):
    def __init__(self, hidden=128, num_down=4):
        super().__init__()
        self.hidden = hidden
        self.num_down = num_down

        self.bridge = ResidualBlock1D(hidden, hidden)

        self.ups = nn.ModuleList()
        self.decs = nn.ModuleList()
        for _ in range(num_down):
            self.ups.append(nn.ConvTranspose1d(hidden, hidden, kernel_size=2, stride=2))
            self.decs.append(ResidualBlock1D(hidden * 2, hidden))

        self.final_conv = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, feat, skips, out_len):
        x = self.bridge(feat)

        
        
        for i in range(self.num_down):
            x = self.ups[i](x)
            skip = skips[-(i + 1)]

            
            if x.shape[-1] != skip.shape[-1]:
                diff = skip.shape[-1] - x.shape[-1]
                if diff > 0:
                    x = F.pad(x, (0, diff))
                else:
                    x = x[..., :skip.shape[-1]]

            x = torch.cat([x, skip], dim=1)
            x = self.decs[i](x)

        out = self.final_conv(x)  
        if out.shape[-1] != out_len:
            out = F.interpolate(out, size=out_len, mode="linear", align_corners=False)
        out = torch.sigmoid(out)
        return out
class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model: int, max_len: int = 20000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  

    def forward(self, x):
        
        T = x.size(1)
        return x + self.pe[:, :T, :]


class DETR1DEmbed(nn.Module):
    def __init__(
        self,
        backbone: SharedConvBackbone1D,
        d_model=128,
        num_queries=64,
        nhead=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        max_len=20000,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.backbone = backbone  

        self.dn_point_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.pos_enc = PositionalEncoding1D(d_model, max_len=max_len)
        self.query_embed = nn.Embedding(num_queries, d_model)

        self.class_head = nn.Linear(d_model, 2)
        self.point_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

        self.heat_head = nn.Conv1d(d_model, 1, kernel_size=1)

    def forward(self, x, dn_query_embed=None, tgt_mask=None):
        
        bb = self.backbone(x)
        feat = bb["feat"]  
        B, C, Tp = feat.shape

        
        heat_logits = self.heat_head(feat)  
        heat_logits = F.interpolate(
            heat_logits, size=x.shape[-1],
            mode="linear", align_corners=False
        )  

        heatmap = torch.sigmoid(heat_logits)

        
        src = feat.permute(0, 2, 1)  
        src = self.pos_enc(src)
        memory = self.encoder(src)

        base_query = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)  
        query = torch.cat([dn_query_embed, base_query], dim=1) if dn_query_embed is not None else base_query

        hs = self.decoder(tgt=query, memory=memory, tgt_mask=tgt_mask)

        pred_logits = self.class_head(hs)
        pred_points = self.point_head(hs)

        return {
            "pred_logits": pred_logits,
            "pred_points": pred_points,
            "heat_logits": heat_logits,
            "heatmap": heatmap,
        }
        

class DETRSharedModel(nn.Module):
    def __init__(self, backbone: SharedConvBackbone1D, **detr_kwargs):
        super().__init__()
        self.backbone = backbone
        self.detr = DETR1DEmbed(backbone=backbone, **detr_kwargs)

        
        self.num_queries = self.detr.num_queries

    def forward(self, x, dn_query_embed=None, tgt_mask=None):
        return self.detr(x, dn_query_embed=dn_query_embed, tgt_mask=tgt_mask)


class UNetSharedModel(nn.Module):
    def __init__(self, backbone: SharedConvBackbone1D, hidden=128, num_down=4):
        super().__init__()
        self.backbone = backbone
        self.head = UNetFromSharedBackbone1D(hidden=hidden, num_down=num_down)

    def forward(self, x):
        bb = self.backbone(x)
        return self.head(bb["feat"], bb["skips"], out_len=x.shape[-1])

class DETRHead1D(nn.Module):
    def __init__(
        self,
        d_model=128,
        num_queries=64,
        nhead=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        max_len=20000,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model

        self.dn_point_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.pos_enc = PositionalEncoding1D(d_model, max_len=max_len)
        self.query_embed = nn.Embedding(num_queries, d_model)

        self.class_head = nn.Linear(d_model, 2)
        self.point_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

        self.heat_head = nn.Conv1d(d_model, 1, kernel_size=1)

    def forward(self, feat, raw_len, dn_query_embed=None, tgt_mask=None):
        
        B, C, Tp = feat.shape

        
        heat_logits = self.heat_head(feat)  
        heat_logits = F.interpolate(
            heat_logits, size=raw_len, mode="linear", align_corners=False
        )  
        heatmap = torch.sigmoid(heat_logits)

        
        src = feat.permute(0, 2, 1)   
        src = self.pos_enc(src)
        memory = self.encoder(src)

        base_query = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)  
        query = torch.cat([dn_query_embed, base_query], dim=1) if dn_query_embed is not None else base_query

        hs = self.decoder(tgt=query, memory=memory, tgt_mask=tgt_mask)

        pred_logits = self.class_head(hs)
        pred_points = self.point_head(hs)

        return {
            "pred_logits": pred_logits,
            "pred_points": pred_points,
            "heat_logits": heat_logits,
            "heatmap": heatmap,
        }

class DETRSharedBCG(nn.Module):
    def __init__(
        self,
        in_channels=1,
        d_model=128,
        num_queries=64,
        num_down=4,
        base_channels=32,
        nhead=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        max_len=20000,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries

        self.backbone = SharedConvBackbone1D(in_channels, d_model, num_down)
        self.head = DETRHead1D(
            d_model=d_model,
            num_queries=num_queries,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )

    def forward(self, x, dn_query_embed=None, tgt_mask=None):
        raw_len = x.shape[-1]
        bb = self.backbone(x)
        return self.head(bb["feat"], raw_len=raw_len, dn_query_embed=dn_query_embed, tgt_mask=tgt_mask)

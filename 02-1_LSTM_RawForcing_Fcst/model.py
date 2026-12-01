#%%
import torch
import torch.nn as nn
from typing import Tuple, Dict

class RunoffLSTM_ED_withStaticFeatEmbedding(nn.Module):
    """
    Encoder (hindcast) LSTM -> state transfer (MLP) -> Decoder (forecast) LSTM
    Static features embedding

    Inputs:
      x_hist: (B, Th, Din_hist)
      x_fcst: (B, Tf, Din_fcst)  (can be same Din)
      static_feat: (B, Din_static)

    Outputs:
      y_fcst_hat: (B, Tf, Dout)
      optionally y_hist_hat: (B, Th, Dout_hist) if return_hindcast=True
    """

    def __init__(
        self,
        din_hist: int = 2,
        din_fcst: int = 2,
        din_static: int = 49,
        hidden_enc: int = 64,
        hidden_dec: int = 64,
        hidden_sfemb: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        dout: int = 1,                # runoff (or distribution params)
        return_hindcast: bool = False,
        out_activation: str = "softplus",
        transfer_hidden: int = 128,    # width of transfer MLP
    ):
        super().__init__()
        self.return_hindcast = return_hindcast
        self.hidden_enc = hidden_enc
        self.hidden_dec = hidden_dec
        self.hidden_sfemb = hidden_sfemb
        self.num_layers = num_layers

        # Encoder / Decoder
        self.encoder = nn.LSTM(
            input_size=din_hist + hidden_sfemb,
            hidden_size=hidden_enc,
            num_layers=num_layers,
            batch_first=True
        )
        self.decoder = nn.LSTM(
            input_size=din_fcst + hidden_sfemb,
            hidden_size=hidden_dec,
            num_layers=num_layers,
            batch_first=True
        )

        # Static features embedding MLP
        self.sfemb = nn.Sequential(
            nn.Linear(din_static, hidden_sfemb),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_sfemb, hidden_sfemb)
        )

        self.dropout = nn.Dropout(dropout)

        # Transfer nets: map (num_layers,B,Henc) -> (num_layers,B,Hdec)
        # simplest: apply same MLP to each layer independently
        self.h_transfer = nn.Sequential(
            nn.Linear(hidden_enc, transfer_hidden),
            nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(transfer_hidden, hidden_dec)
        )
        self.c_transfer = nn.Sequential(
            nn.Linear(hidden_enc, transfer_hidden),
            nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(transfer_hidden, hidden_dec)
        )

        # Heads
        if self.return_hindcast:
            self.hindcast_head = nn.Linear(hidden_enc, dout)
        self.forecast_head = nn.Linear(hidden_dec, dout)

        # Activation
        if out_activation == "softplus":
            self.out_act = nn.Softplus()
        elif out_activation == "relu":
            self.out_act = nn.ReLU()
        else:
            self.out_act = nn.Identity()

    def _transfer_state(self, h_enc: torch.Tensor, c_enc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        h_enc, c_enc: (L, B, Henc)
        return h_dec0, c_dec0: (L, B, Hdec)
        """
        L, B, _ = h_enc.shape
        # apply MLP layer-wise
        h_dec = []
        c_dec = []
        for l in range(L):
            h_dec.append(self.h_transfer(h_enc[l]))  # (B,Hdec)
            c_dec.append(self.c_transfer(c_enc[l]))  # (B,Hdec)
        h_dec0 = torch.stack(h_dec, dim=0)
        c_dec0 = torch.stack(c_dec, dim=0)
        return h_dec0, c_dec0

    def forward(self, x_hist: torch.Tensor, x_fcst: torch.Tensor, static_feat: torch.Tensor) \
        -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns:
          y_fcst_hat: (B, Tf, Dout)
          diag: dict, may include y_hist_hat
        """
        diag: Dict[str, torch.Tensor] = {}

        # ---- Static features embedding
        sfemb = self.sfemb(static_feat)  # (B,Hsfemb)

        # ---- Encoder (hindcast)
        x_hist_sfemb = torch.cat([x_hist, sfemb.unsqueeze(1).expand(-1, x_hist.shape[1], -1)], dim=-1)  # (B,Th,Din_hist+Hsfemb)
        enc_out, (h_enc, c_enc) = self.encoder(x_hist_sfemb)  # enc_out: (B,Th,Henc)
        enc_out = self.dropout(enc_out)

        if self.return_hindcast:
            y_hist_hat = self.out_act(self.hindcast_head(enc_out))  # (B,Th,Dout)
            diag["y_hist_hat"] = y_hist_hat
        
        # ---- Transfer state
        h0_dec, c0_dec = self._transfer_state(h_enc, c_enc)
        diag["h0_dec"] = h0_dec
        diag["c0_dec"] = c0_dec

        # ---- Decoder (forecast)
        x_fcst_sfemb = torch.cat([x_fcst, sfemb.unsqueeze(1).expand(-1, x_fcst.shape[1], -1)], dim=-1)  # (B,Tf,Din_fcst+Hsfemb)
        dec_out, (h_dec, c_dec) = self.decoder(x_fcst_sfemb, (h0_dec, c0_dec))  # (B,Tf,Hdec)
        dec_out = self.dropout(dec_out)
        y_fcst_hat = self.out_act(self.forecast_head(dec_out))            # (B,Tf,Dout)

        diag["h_enc"] = h_enc
        diag["c_enc"] = c_enc
        diag["h_dec"] = h_dec
        diag["c_dec"] = c_dec
        return y_fcst_hat, diag





# model = RunoffLSTM_ED_withStaticFeatEmbedding(
#     din_hist=2, din_fcst=2, din_static=49,
#     hidden_enc=64, hidden_dec=64, hidden_sfemb=64,
#     num_layers=2, dropout=0.2, dout=1, return_hindcast=True, out_activation="softplus", transfer_hidden=128)

# x_warm = torch.randn((10, 28, 2))
# x_fcst = torch.randn((10, 4, 2))
# static_feat = torch.randn((10, 49))

# y_fcst_hat, diag = model(x_warm, x_fcst, static_feat)





# %%

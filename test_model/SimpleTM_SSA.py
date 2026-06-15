import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_Encoder import Encoder, EncoderLayer
from layers.SWTAttention_Family import GeomAttentionLayer, GeomAttention
from layers.Embed import DataEmbedding_inverted
from sc_model.SSA import SequenceShuffleAttention


class PTeLU(nn.Module):
    def __init__(self, alpha=0.3, btta=0.3, learnable=False):
        super(PTeLU, self).__init__()
        if learnable:
            self.alpha = nn.Parameter(torch.tensor(alpha) )
            self.beta = nn.Parameter(torch.tensor(btta))
        else:
            self.register_buffer('alpha', torch.tensor(alpha))
            self.register_buffer('beta', torch.tensor(btta))

    def forward(self, x):
        return self.beta * x * torch.tanh(torch.exp(self.alpha * x))

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.geomattn_dropout = configs.geomattn_dropout
        self.alpha = configs.alpha
        self.kernel_size = configs.kernel_size

        enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, 
                                               configs.embed, configs.freq, configs.dropout)
        self.enc_embedding = enc_embedding

        encoder = Encoder(
            [  
                EncoderLayer(
                    GeomAttentionLayer(
                        GeomAttention(
                            False, configs.factor, attention_dropout=configs.dropout, 
                            output_attention=configs.output_attention, alpha=self.alpha
                        ),
                        configs.d_model, 
                        requires_grad=configs.requires_grad, 
                        wv=configs.wv, 
                        m=configs.m, 
                        d_channel=configs.dec_in, 
                        kernel_size=self.kernel_size, 
                        geomattn_dropout=self.geomattn_dropout
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for l in range(configs.e_layers) 
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.encoder = encoder

        # 插入SSA模块
        self.ssa = SequenceShuffleAttention(
            in_features=configs.enc_in,
            out_features=configs.enc_in,
            group=4,  # 可以根据需要调整分组数
            input_resolution=(1, 1)  # 根据实际情况调整输入分辨率   631.6787
        )

        projector = nn.Linear(configs.d_model, self.pred_len, bias=True)
        self.projector = projector
        self.endlinear = nn.Sequential(nn.Linear(12, 128),
                                       # PTeLU(),
                                       # nn.Mish(),
                                       # nn.GELU(),
                                       # nn.PReLU(),
                                       # nn.ReLU(),
                                       nn.Linear(128, 64),           #第三层relu646  第三层ptelu643
                                       # PTeLU(),
                                       # nn.ELU(),
                                       # nn.Mish(),
                                       # nn.Linear(64, 32),
                                       # PTeLU(),
                                       # nn.ReLU(),
                                       nn.Linear(64, 32),
                                       # nn.ReLU(),
                                       PTeLU(),
                                       nn.Linear(32, 3)




                                       )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev
            # x_enc = x_enc / stdev

        _, _, N = x_enc.shape
        x_enc = x_enc.permute(0, 2, 1)
        x_enc = x_enc.permute(0, 2, 1)
        enc_embedding = self.enc_embedding
        encoder = self.encoder
        projector = self.projector
        # Linear Projection             B L N -> B L' (pseudo temporal tokens) N 
        enc_out = enc_embedding(x_enc, x_mark_enc)

        # SimpleTM Layer                B L' N -> B L' N
        enc_out, attns = encoder(enc_out, attn_mask=None)

        # # 应用SSA模块
        # # 重塑enc_out以适配SSA的输入格式 (B, L', N) -> (B, N, 1, L')
        # batch_size, seq_len, enc_in = enc_out.shape
        # enc_out_4d = enc_out.unsqueeze(3)  # (B, d_model, 1, seq_len)
        #
        # # 通过SSA模块
        # enc_out_ssa = self.ssa(enc_out_4d)
        #
        # # 恢复形状
        # enc_out = enc_out_ssa.squeeze(3)  # (B, seq_len, d_model)

        # Output Projection             B L' N -> B H (Horizon) N
        dec_out = projector(enc_out).permute(0, 2, 1)[:, :, :N]

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out, attns


    def forward(self, x_enc, x_mark_enc = None, x_dec = None, x_mark_dec = None, mask=None):
        x_enc = x_enc.squeeze(1).permute(0, 2, 1)

        dec_out, attns = self.forecast(x_enc, None, None, None)
        dec_out = self.endlinear(dec_out)

        return dec_out
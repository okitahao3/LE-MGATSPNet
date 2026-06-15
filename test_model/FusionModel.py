import torch
import torch.nn as nn
from test_model.SimpleTM import Model as SimpleTMModel
from test_model.PatchMLP import Model as PatchMLPModel


class PTeLU(nn.Module):
    def __init__(self, alpha=1.0, btta=1.0, learnable=False):
        super(PTeLU, self).__init__()
        if learnable:
            self.alpha = nn.Parameter(torch.tensor(alpha) )
            self.beta = nn.Parameter(torch.tensor(btta))
        else:
            self.register_buffer('alpha', torch.tensor(alpha))
            self.register_buffer('beta', torch.tensor(btta))

    def forward(self, x):
        return self.beta * x * torch.tanh(torch.exp(self.alpha * x))

class SequentialFusionModel(nn.Module):    #串联融合
    def __init__(self, configs):
        super(SequentialFusionModel, self).__init__()

        # 初始化两个子模型
        self.simple_tm = SimpleTMModel(configs)
        self.casa = PatchMLPModel(configs)

        # 串联融合层 - 关键修改点
        # 两个模型各输出3个通道，拼接后为6个通道
        self.fusion_layer = nn.Sequential(
            nn.Linear(6, 32),  # 输入6维，输出32维
            # nn.ReLU(),
            # PTeLU(),
            # nn.Dropout(0.1),  #0.1、0.2 618.8
            nn.Linear(32, 64),
            # nn.ReLU(),
            PTeLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 3)  # 最终输出3维
        )
        # self.fusion_layer = nn.Sequential(
        #     nn.Linear(6, 64),  # 输入6维，输出32维
        #     # nn.ReLU(),
        #     # PTeLU(),
        #     # nn.Dropout(0.1),  #0.1、0.2 618.8
        #     nn.Linear(64, 64),
        #
        #     nn.ReLU(),
        #     nn.Dropout(0.1),
        #     nn.Linear(64, 3)  # 最终输出3维
        # )

    def forward(self, x_enc):
        # 第一个模型处理
        output1 = self.simple_tm(x_enc)  # 形状: [B, pred_len, 3]

        # 第二个模型处理
        output2 = self.casa(x_enc)  # 形状: [B, pred_len, 3]

        # 串联拼接 - 关键操作
        combined = torch.cat([output1, output2], dim=-1)  # 形状: [B, pred_len, 6]

        # 融合层处理
        final_output = self.fusion_layer(combined)  # 形状: [B, pred_len, 3]

        return final_output


class ParallelFusionModel(nn.Module):    #并行融合
    def __init__(self, configs):
        super(ParallelFusionModel, self).__init__()

        self.simple_tm = SimpleTMModel(configs)
        self.casa = PatchMLPModel(configs)

        # 可学习的权重参数 - 关键修改点
        # 初始化两个模型的权重，可以相等也可以不同
        self.alpha = nn.Parameter(torch.tensor(0.5))  # SimpleTM的权重
        self.beta = nn.Parameter(torch.tensor(0.5))  # PatchMLP的权重

        # 可选：添加一个小的调整网络
        self.adjust_net = nn.Sequential(
            nn.Linear(3, 16),
            # nn.Linear(16, 32),
            # nn.ReLU(),
            PTeLU(),
            nn.Linear(16, 3)
        )

    def forward(self, x_enc):
        output1 = self.simple_tm(x_enc)  # [B, pred_len, 3]
        output2 = self.casa(x_enc)  # [B, pred_len, 3]

        # 加权融合 - 关键操作
        # 使用softmax确保权重和为1
        weights = torch.softmax(torch.stack([self.alpha, self.beta]), dim=0)
        final_output = weights[0] * output1 + weights[1] * output2

        # 可选：对融合结果进行微调
        final_output = self.adjust_net(final_output) + final_output

        return final_output


class MultiScaleFusionModel(nn.Module):    #多尺度融合
    def __init__(self, configs):
        super(MultiScaleFusionModel, self).__init__()

        self.simple_tm = SimpleTMModel(configs)
        self.casa = PatchMLPModel(configs)

        # 注意力融合机制 - 关键修改点
        self.attention_fusion = nn.Sequential(
            nn.Linear(6, 32),  # 输入两个模型拼接的6维特征
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),  # 输出两个权重
            nn.Softmax(dim=-1)  # 在最后一个维度做softmax
        )

        # 最终投影层
        self.final_projection = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 3)
        )

    def forward(self, x_enc):
        output1 = self.simple_tm(x_enc)  # [B, pred_len, 3]
        output2 = self.casa(x_enc)  # [B, pred_len, 3]

        # 拼接特征
        combined = torch.cat([output1, output2], dim=-1)  # [B, pred_len, 6]

        # 计算注意力权重 - 关键操作
        attention_weights = self.attention_fusion(combined)  # [B, pred_len, 2]

        # 应用注意力权重
        attended_output1 = output1 * attention_weights[:, :, 0:1]  # 保持维度
        attended_output2 = output2 * attention_weights[:, :, 1:2]

        # 再次拼接加权的输出
        final_combined = torch.cat([attended_output1, attended_output2], dim=-1)

        # 最终投影
        final_output = self.final_projection(final_combined)

        return final_output


class ResidualFusionModel(nn.Module):  #残差融合
    def __init__(self, configs):
        super(ResidualFusionModel, self).__init__()

        self.simple_tm = SimpleTMModel(configs)
        self.casa = PatchMLPModel(configs)

        # 残差调整网络 - 关键修改点
        self.residual_adjust = nn.Sequential(
            nn.Linear(3, 32),  # 输入PatchMLP的3维输出
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3)  # 输出3维残差调整
        )

        # 门控机制，控制残差的影响程度
        self.gate = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()  # 输出0-1之间的门控值
        )

    def forward(self, x_enc):
        # 主模型（SimpleTM）
        main_output = self.simple_tm(x_enc)  # [B, pred_len, 3]

        # 辅助模型（PatchMLP）提供残差
        residual_output = self.casa(x_enc)  # [B, pred_len, 3]

        # 调整残差
        adjusted_residual = self.residual_adjust(residual_output)

        # 计算门控值
        combined = torch.cat([main_output, residual_output], dim=-1)
        gate_value = self.gate(combined)

        # 最终输出 = 主输出 + 门控后的调整残差
        final_output = main_output + gate_value * adjusted_residual

        return final_output

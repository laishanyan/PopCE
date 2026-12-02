import torch.nn.functional as F
import torch
import torch.nn as nn
from .ViTrans import PretrainedViT
from .BERT import Bert
from .PopCon1 import PopulationConstructor
from .PCE import PopulationComplementaryEvolution
from .PopSA import PopulationSelectionAggregation
from .PopCEM import PopulationComplementaryEvolution


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Model(nn.Module):
    def __init__(self, config):
        super(Model, self).__init__()
        self.fc1 = nn.Linear(config.dim_model, config.num_classes)
        # self.vit = ViT(config)

        self.dropout = nn.Dropout(config.dropout)
        self.ln = nn.LayerNorm(config.dim_model)
        self.bert = Bert(config)
        self.popcon = PopulationConstructor(dim=config.dim_model, P_t=8, P_v=8, dropout=0.1, add_global_individual=True)
        self.pce = PopulationComplementaryEvolution()
        self.popsa = PopulationSelectionAggregation()
        self.vitrans = PretrainedViT(model_path=config.vit_path)
        self.softmax = nn.Softmax(dim=1)

    def vit_encoder(self, x):
        features = self.vitrans(x)
        cls = features['cls_token']
        img = features['img_token']
        return img, cls.squeeze(1)

    def forward(self, x):
        img = x[0]
        context = x[1]  # 输入的句子
        mask = x[3]  # 对padding部分进行mask，和句子一个size，padding部分用0表示，如：[1, 1, 1, 1, 0, 0]
        # labels = x[4]
        text, text_cls = self.bert(context, mask)
        img, img_cls = self.vit_encoder(img)
        out = self.popcon(text, img)
        evolved_pop0, _ = self.pce(out)
        evolved_pop, h_evo = self.pce(evolved_pop0)
        h = self.popsa(evolved_pop)
        h = self.dropout(h)
        h = self.fc1(h)
        return h
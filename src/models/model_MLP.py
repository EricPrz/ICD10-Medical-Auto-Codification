from torch import nn
import torch.nn.functional as F

class MLP_gemini(nn.Module):
    def __init__(self, features_in, classes, hidden_layer_dim=1024):
        super(MLP, self).__init__()

        self.layer1 = nn.Sequential(
            nn.Linear(features_in, hidden_layer_dim),
            nn.BatchNorm1d(hidden_layer_dim),  # Normalitza els senyals interns
            nn.GELU(),  # Millor que ReLU per NLP
            nn.Dropout(0.4),
        )

        self.layer2 = nn.Sequential(
            nn.Linear(hidden_layer_dim, hidden_layer_dim // 2),  # Creem un "embut" a 512
            nn.BatchNorm1d(hidden_layer_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
        )

        # Capa final de sortida
        self.out = nn.Linear(hidden_layer_dim // 2, classes)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.out(x)
        return x

class MLP(nn.Module):
    def __init__(self,features_in,classes,hidden_layer_dim=1024):
        super(MLP, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(features_in, hidden_layer_dim),
            nn.ReLU(),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_layer_dim, classes),

        )
    def forward(self, x):
        # EL TRUC DEL COSINUS: Normalitzem els embeddings a longitud 1
        # Això obliga a la primera capa a processar direccions (angles) en lloc de magnituds
        #x = F.normalize(x, p=2, dim=1)
        out = self.layer1(x)
        out = self.layer2(out)
        return out
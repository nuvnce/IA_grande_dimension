# models/ae3d.py
# --------------------------------------------
# AutoEncoder 3D minimaliste mais solide :
# - Blocs résiduels 3D
# - Down/Up-sampling par stride 2
# - InstanceNorm pour stabilité
# --------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch)
        # chemin résiduel si changement de dimension/stride
        self.skip = None
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False)

    def forward(self, x):
        identity = x
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.skip is not None:
            identity = self.skip(x)
        out = F.relu(out + identity)
        return out

class Encoder3D(nn.Module):
    """
    Encode un volume [B,1,D,H,W] en un tenseur de features [B,C,D',H',W'].
    La profondeur spatiale est réduite par 2 à chaque bloc downsample.
    """
    def __init__(self, in_ch=1, base_ch=32, depth=4):
        super().__init__()
        chs = [base_ch * (2**i) for i in range(depth)]  # 32,64,128,256 si base=32, depth=4
        layers = []
        # premier bloc (stride 1)
        layers.append(ResBlock3D(in_ch, chs[0], stride=1))
        # blocs suivants (downsample stride=2)
        for i in range(1, depth):
            layers.append(ResBlock3D(chs[i-1], chs[i], stride=2))
        self.layers = nn.ModuleList(layers)
        self.out_ch = chs[-1]

    def forward(self, x):
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)  # on garde si besoin de skip (optionnel)
        return x, feats  # x = bottleneck

class Decoder3D(nn.Module):
    """
    Décode des features [B,C,D',H',W'] en volume reconstruit [B,1,D,H,W].
    Utilise ConvTranspose3d pour upsample. (On peut concat des skips si on veut)
    """
    def __init__(self, out_ch=1, base_ch=32, depth=4):
        super().__init__()
        chs = [base_ch * (2**i) for i in range(depth)][::-1]  # 256,128,64,32
        ups  = []
        blks = []
        for i in range(len(chs)-1):
            ups.append(nn.ConvTranspose3d(chs[i], chs[i+1], 2, stride=2))
            blks.append(ResBlock3D(chs[i+1], chs[i+1], stride=1))
        self.ups  = nn.ModuleList(ups)
        self.blks = nn.ModuleList(blks)
        self.out  = nn.Conv3d(chs[-1], out_ch, 1)

    def forward(self, x):
        for up, blk in zip(self.ups, self.blks):
            x = up(x)
            x = blk(x)
        x = self.out(x)
        return x

class AE3D(nn.Module):
    """
    AutoEncoder 3D = Encoder3D + Decoder3D
    - enc(...) -> features bottleneck
    - dec(features) -> reconstruction
    """
    def __init__(self, in_ch=1, base_ch=32, depth=4):
        super().__init__()
        self.encoder = Encoder3D(in_ch=in_ch, base_ch=base_ch, depth=depth)
        self.decoder = Decoder3D(out_ch=in_ch, base_ch=base_ch, depth=depth)
        self.feature_dim = self.encoder.out_ch

    def encode(self, x):
        z, _ = self.encoder(x)
        return z

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z, _ = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

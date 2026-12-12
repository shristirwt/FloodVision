from pathlib import Path
import numpy as np
import torch
from torch import nn

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channels,out_channels,3,padding=1,bias=False),nn.BatchNorm2d(out_channels),nn.ReLU(inplace=True),nn.Conv2d(out_channels,out_channels,3,padding=1,bias=False),nn.BatchNorm2d(out_channels),nn.ReLU(inplace=True))
    def forward(self,x): return self.conv(x)

class UNet(nn.Module):
    def __init__(self,in_channels=3,out_channels=4):
        super().__init__()
        self.enc1=DoubleConv(in_channels,16); self.enc2=DoubleConv(16,32); self.enc3=DoubleConv(32,64); self.enc4=DoubleConv(64,128)
        self.pool=nn.MaxPool2d(2); self.bottleneck=DoubleConv(128,256)
        self.up4=nn.ConvTranspose2d(256,128,2,2); self.dec4=DoubleConv(256,128)
        self.up3=nn.ConvTranspose2d(128,64,2,2); self.dec3=DoubleConv(128,64)
        self.up2=nn.ConvTranspose2d(64,32,2,2); self.dec2=DoubleConv(64,32)
        self.up1=nn.ConvTranspose2d(32,16,2,2); self.dec1=DoubleConv(32,16)
        self.output=nn.Conv2d(16,out_channels,1)
    def forward(self,x):
        e1=self.enc1(x); e2=self.enc2(self.pool(e1)); e3=self.enc3(self.pool(e2)); e4=self.enc4(self.pool(e3)); b=self.bottleneck(self.pool(e4))
        d4=self.dec4(torch.cat([self.up4(b),e4],1)); d3=self.dec3(torch.cat([self.up3(d4),e3],1)); d2=self.dec2(torch.cat([self.up2(d3),e2],1)); d1=self.dec1(torch.cat([self.up1(d2),e1],1))
        return self.output(d1)

def load_model(path,device='cpu'):
    model=UNet().to(device)
    model.load_state_dict(torch.load(Path(path),map_location=device,weights_only=True),strict=True)
    return model.eval()

@torch.inference_mode()
def predict(model, post, valid, patch_size=256, batch_size=4):
    h,w=valid.shape; result=np.zeros((4,h,w),np.float32)
    device=next(model.parameters()).device
    coords=[(y,x) for y in range(0,h,patch_size) for x in range(0,w,patch_size)]
    for start in range(0,len(coords),batch_size):
        patches=[]; meta=[]
        for y,x in coords[start:start+batch_size]:
            a=post[y:y+patch_size,x:x+patch_size]; ph,pw=a.shape[:2]
            p=np.zeros((3,patch_size,patch_size),np.float32); p[:,:ph,:pw]=a.transpose(2,0,1)/255
            patches.append(p); meta.append((y,x,ph,pw))
        probs=torch.sigmoid(model(torch.from_numpy(np.stack(patches)).to(device))).cpu().numpy()
        for p,(y,x,ph,pw) in zip(probs,meta): result[:,y:y+ph,x:x+pw]=p[:,:ph,:pw]
    result[:,~valid]=0
    return result

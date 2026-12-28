"""Bentuk kedua model. Badan dari ImageNet, lalu rata-rata global dan satu lapisan linear untuk 31 kelas."""
import torch
from torch import nn
from torchvision import models


def normalkan(x):
    rata = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    simpang = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - rata) / simpang


class ModelRempah(nn.Module):
    def __init__(self, badan, fitur, kelas):
        super().__init__()
        self.badan = badan
        self.akhir = nn.Sequential(nn.Dropout(0.3), nn.Linear(fitur, kelas))

    def forward(self, x):
        peta = self.badan(x)                         # n x fitur x 7 x 7
        return self.akhir(peta.mean((2, 3))), peta


def buat_model(nama, kelas, pralatih=False):
    if nama == "mobilenetv2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2 if pralatih else None)
        return ModelRempah(m.features, 1280, kelas)
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pralatih else None)
    return ModelRempah(nn.Sequential(*list(m.children())[:-2]), 2048, kelas)


class DenganPeta(nn.Module):
    """Versi untuk web: gambar 0-1 masuk, keluar skor 31 kelas dan peta panas 7 x 7 tiap kelas.

    Karena lapisan akhirnya hanya rata-rata global + linear, peta ini sama dengan Grad-CAM
    sebelum bagian negatifnya dibuang (hanya beda faktor skala), jadi tidak perlu gradien di browser.
    """
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("rata", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("simpang", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        skor, peta = self.m((x - self.rata) / self.simpang)
        bobot = self.m.akhir[1].weight
        return skor, nn.functional.conv2d(peta, bobot.view(bobot.shape[0], bobot.shape[1], 1, 1))

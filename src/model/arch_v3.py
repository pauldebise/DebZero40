"""Gamme v3 : architectures définies par leur budget d'opérations, pas par leurs paramètres.

Principes, chacun choisi pour une raison mesurable :

* **bloc à goulot inversé** (convolution profonde k×k, élargissement 1×1, projection 1×1) :
  à nombre d'opérations égal, il porte plus de canaux que la convolution 3×3 classique ;
* **tête de politique bilinéaire** : le logit d'un coup est le produit scalaire entre les
  caractéristiques de sa case de départ et de sa case d'arrivée. Le réseau apprend des
  relations entre cases, pas des index de coups, et la tête ne coûte presque rien ;
* **tête de valeur WDL + coups restants (MLH)** : la seconde sortie force le tronc à
  encoder la phase de partie, pour un coût négligeable ;
* **entrée NHWC 17 plans**, même contrat que la gamme précédente : le moteur n'a pas à
  changer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.nets import POLICY_SIZE, ResidualBlock
from src.utils.lc0_moves import LC0_MOVES

BOARD = 8


def _square(name: str) -> int:
    """``"e4"`` -> indice de case 0-63 dans l'ordre des plans (rang 8 en premier)."""
    file_idx = ord(name[0]) - ord("a")
    rank_idx = int(name[1]) - 1
    return rank_idx * BOARD + file_idx


def move_indices() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construit les tables (départ, arrivée, type de promotion) des 1858 coups."""
    froms, tos, promos = [], [], []
    for uci in LC0_MOVES:
        froms.append(_square(uci[0:2]))
        tos.append(_square(uci[2:4]))
        suffix = uci[4:5]
        promos.append({"": 0, "q": 1, "r": 2, "b": 3}[suffix])
    return (
        torch.tensor(froms, dtype=torch.long),
        torch.tensor(tos, dtype=torch.long),
        torch.tensor(promos, dtype=torch.long),
    )


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, ratio: int = 8):
        super().__init__()
        hidden = max(channels // ratio, 4)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s))))
        return x * s


class InvertedBottleneck(nn.Module):
    """Convolution profonde k×k, élargissement, projection, excitation, résidu."""

    def __init__(self, channels: int, kernel: int = 5, expand: int = 3,
                 se: bool = True, se_ratio: int = 8):
        super().__init__()
        hidden = channels * expand
        self.dw = nn.Conv2d(channels, channels, kernel, padding=kernel // 2,
                            groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.pw2 = nn.Conv2d(hidden, channels, 1, bias=False)
        self.se = SqueezeExcite(channels, se_ratio) if se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.bn1(self.dw(x)))
        y = F.silu(self.bn2(self.pw1(y)))
        y = self.se(self.pw2(y))
        return x + y


class GlobalContext(nn.Module):
    """Contexte global à coût quasi nul (GCNet) : agrège toute la position par canal."""

    def __init__(self, channels: int, ratio: int = 4):
        super().__init__()
        hidden = max(channels // ratio, 4)
        self.conv1 = nn.Conv2d(channels, hidden, 1)
        self.conv2 = nn.Conv2d(hidden, channels, 1)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3), keepdim=True)
        ctx = self.conv2(F.silu(self.conv1(pooled)))
        return x + ctx


class VitBlock(nn.Module):
    """Bloc transformer pré-LN, MLP à expansion 4."""

    def __init__(self, channels: int, heads: int = 8, mlp: int = 4):
        super().__init__()
        self.n1 = nn.LayerNorm(channels)
        self.att = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.n2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * mlp),
            nn.GELU(),
            nn.Linear(channels * mlp, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class BilinearPolicyHead(nn.Module):
    """Logit(coup) = <q(case de départ), k(case d'arrivée)> + biais de promotion."""

    def __init__(self, channels: int, dim: int = 32, policy_size: int = POLICY_SIZE):
        super().__init__()
        self.proj = nn.Conv2d(channels, dim, 1, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.promo_bias = nn.Parameter(torch.zeros(4))
        froms, tos, promos = move_indices()
        self.register_buffer("froms", froms, persistent=False)
        self.register_buffer("tos", tos, persistent=False)
        self.register_buffer("promos", promos, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn(self.proj(x)))              # (B, d, 8, 8)
        h = h.permute(0, 2, 3, 1).reshape(x.shape[0], BOARD * BOARD, -1)
        q = self.q(h)                                   # (B, 64, d)
        k = self.k(h)                                   # (B, 64, d)
        scores = q @ k.transpose(1, 2)                  # (B, 64, 64) : toutes les paires
        logits = scores[:, self.froms, self.tos]        # (B, 1858)
        return logits + self.promo_bias[self.promos]


class DensePolicyHead(nn.Module):
    """Tête historique : aplatissement puis deux couches denses (témoin de comparaison)."""

    def __init__(self, channels: int, bottleneck: int = 128, policy_size: int = POLICY_SIZE):
        super().__init__()
        self.proj = nn.Conv2d(channels, 32, 1, bias=False)
        self.bn = nn.BatchNorm2d(32)
        self.fc1 = nn.Linear(32 * BOARD * BOARD, bottleneck)
        self.fc2 = nn.Linear(bottleneck, policy_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn(self.proj(x)))
        h = h.permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        return self.fc2(F.silu(self.fc1(h)))


class HybridPolicyHead(nn.Module):
    """Bilinéaire + un biais global par coup, appris sur la position entière."""

    def __init__(self, channels: int, dim: int = 32, policy_size: int = POLICY_SIZE):
        super().__init__()
        self.bilinear = BilinearPolicyHead(channels, dim, policy_size)
        self.global_bias = nn.Linear(channels, policy_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3))
        return self.bilinear(x) + self.global_bias(pooled)


class ValueHead(nn.Module):
    """Trois sorties WDL et une sortie « nombre de coups restants »."""

    def __init__(self, channels: int, hidden: int = 64, val_channels: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(channels, val_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(val_channels)
        self.fc1 = nn.Linear(val_channels * BOARD * BOARD, hidden)
        self.fc2 = nn.Linear(hidden, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = F.silu(self.bn(self.conv(x)))
        v = v.permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        return self.fc2(F.silu(self.fc1(v)))


@dataclass
class V3Config:
    """Description d'un modèle de la gamme.

    ``blocks`` et ``filters`` fixent le coût du tronc ; ``head`` le type de tête de
    politique ; ``block`` le type de bloc résiduel (``ib`` moderne ou ``res`` classique,
    ce dernier servant de témoin) ; ``context`` ajoute (ou non) un bloc de contexte global.
    """

    name: str = "nano"
    blocks: int = 6
    filters: int = 40
    expand: int = 3
    kernel: int = 5
    se: bool = True
    head: str = "bilinear"
    head_dim: int = 32
    block: str = "ib"
    context: int = 0
    context_mid: bool = False
    value_channels: int = 1
    value_hidden: int = 64
    planes: int = 17
    policy_size: int = POLICY_SIZE
    vit_blocks: int = 0      # nombre de blocs d'attention après le tronc CNN
    vit_heads: int = 8
    vit_patch: int = 1       # 1 = 64 jetons, 2 = 16 jetons (grille 4×4)
    vit_mlp: int = 4
    extras: dict = field(default_factory=dict)


#: Budgets de latence visés sur un cœur du VPS, en millisecondes par position.
#: Les opérations ne prédisent pas les millisecondes : un bloc res 3×3 exécute ~1,7× plus
#: d'opérations par milliseconde qu'un bloc à goulot inversé. C'est le temps qui décide.
# Le palier large n'est plus un palier de jeu mais d'évaluation hors ligne.
LATENCY_BUDGET_MS = {"nano": 0.43, "small": 1.2, "medium": 1.8, "large": 50.0}


class DebZeroV3(nn.Module):
    def __init__(self, cfg: V3Config):
        super().__init__()
        if cfg.vit_patch > 1 and cfg.blocks > 0:
            raise ValueError(
                f"vit_patch={cfg.vit_patch} incompatible avec blocks={cfg.blocks} > 0"
            )
        self.cfg = cfg
        stem_stride = cfg.vit_patch if cfg.blocks == 0 else 1
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.planes, cfg.filters, 3, stride=stem_stride, padding=1, bias=False),
            nn.BatchNorm2d(cfg.filters),
            nn.SiLU(),
        )
        trunk = []
        mid_idx = cfg.blocks // 2
        mid_inserted = False
        for i in range(cfg.blocks):
            if cfg.block == "ib":
                trunk.append(InvertedBottleneck(cfg.filters, cfg.kernel, cfg.expand, cfg.se))
            elif cfg.block == "res":
                # Témoin : le bloc classique de la gamme précédente, à filtres égaux.
                trunk.append(ResidualBlock(cfg.filters, use_se=cfg.se))
            else:
                raise ValueError(f"bloc inconnu : {cfg.block!r}")
            if cfg.context_mid and cfg.context >= 1 and not mid_inserted and (i + 1) == mid_idx:
                trunk.append(GlobalContext(cfg.filters))
                mid_inserted = True
        rem_ctx = cfg.context - (1 if mid_inserted else 0)
        for _ in range(max(0, rem_ctx)):
            trunk.append(GlobalContext(cfg.filters))
        self.trunk = nn.Sequential(*trunk)

        if cfg.vit_blocks > 0:
            grid = BOARD // stem_stride
            self._vit_grid = grid
            self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid, cfg.filters))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.vit = nn.Sequential(
                *[VitBlock(cfg.filters, cfg.vit_heads, cfg.vit_mlp) for _ in range(cfg.vit_blocks)]
            )
            self.vit_norm = nn.LayerNorm(cfg.filters)
            self.vit_up = (
                nn.ConvTranspose2d(cfg.filters, cfg.filters, 2, stride=2)
                if grid != BOARD
                else None
            )
        else:
            self.vit = None

        if cfg.head == "bilinear":
            self.policy = BilinearPolicyHead(cfg.filters, cfg.head_dim, cfg.policy_size)
        elif cfg.head == "dense":
            self.policy = DensePolicyHead(cfg.filters, cfg.head_dim, cfg.policy_size)
        elif cfg.head == "hybrid":
            self.policy = HybridPolicyHead(cfg.filters, cfg.head_dim, cfg.policy_size)
        else:
            raise ValueError(f"tête inconnue : {cfg.head!r}")

        self.value = ValueHead(cfg.filters, hidden=cfg.value_hidden,
                               val_channels=cfg.value_channels)

    def forward(self, x: torch.Tensor, legal_mask: torch.Tensor | None = None):
        x = x.permute(0, 3, 1, 2).contiguous()   # NHWC -> NCHW
        x = self.trunk(self.stem(x))
        if self.vit is not None:
            b = x.shape[0]
            g = self._vit_grid
            c = self.cfg.filters
            tokens = x.permute(0, 2, 3, 1).reshape(b, g * g, c)
            tokens = tokens + self.pos_embed[:, : g * g]
            tokens = self.vit_norm(self.vit(tokens))
            x = tokens.reshape(b, g, g, c).permute(0, 3, 1, 2).contiguous()
            if self.vit_up is not None:
                x = self.vit_up(x)

        logits = self.policy(x).float()
        if legal_mask is not None:
            logits = logits + (1.0 - legal_mask.float()) * -1e9
        policy = F.softmax(logits, dim=-1)

        v = self.value(x)
        wdl = F.softmax(v[:, :3], dim=-1)
        mlh = F.softplus(v[:, 3:4])              # coups restants, positif
        return policy, wdl, mlh


#: Modèles de la gamme, du plus léger au plus lourd.
PRESETS = {
    "nano": V3Config(name="nano", blocks=6, filters=40, expand=3, kernel=5,
                     head="bilinear", head_dim=32, context=0),
    # Variantes d'ablation pour le nano, à budget d'opérations comparable.
    "nano_dense": V3Config(name="nano_dense", blocks=6, filters=40, expand=3, kernel=5,
                           head="dense", head_dim=96, context=0),
    "nano_hybrid": V3Config(name="nano_hybrid", blocks=6, filters=40, expand=3, kernel=5,
                            head="hybrid", head_dim=32, context=0),
    "nano_res": V3Config(name="nano_res", blocks=6, filters=40, expand=1, kernel=3,
                         head="bilinear", head_dim=32, block="res", context=0),
    "nano_dw3": V3Config(name="nano_dw3", blocks=8, filters=40, expand=3, kernel=3,
                         head="bilinear", head_dim=32, context=0),
    "nano_res4": V3Config(name="nano_res4", blocks=4, filters=40, expand=1, kernel=3,
                          head="bilinear", head_dim=32, block="res", context=0),
    "nano_res4_wide": V3Config(name="nano_res4_wide", blocks=4, filters=48, expand=1, kernel=3,
                               head="bilinear", head_dim=40, block="res", context=0),
    "nano_ib48": V3Config(name="nano_ib48", blocks=6, filters=48, expand=3, kernel=5,
                          head="bilinear", head_dim=32, context=0),
    "nano_dense160": V3Config(name="nano_dense160", blocks=6, filters=40, expand=3, kernel=5,
                              head="dense", head_dim=160, context=0),
    "small": V3Config(name="small", blocks=8, filters=56, expand=3, kernel=5,
                      head="bilinear", head_dim=40, context=1),
    # Variantes de criblage à l'échelle small. Le bloc à goulot inversé paie la
    # convolution profonde ~2× par opération : un tronc classique moins profond tient
    # le même budget de millisecondes avec un peu plus d'opérations comptées.
    # Mesuré sur un cœur du VPS : small 0,65 ms (11,06 M op), small_res3 0,48 ms
    # (11,54 M), small_res4 0,56 ms (15,16 M).
    "small_res3": V3Config(name="small_res3", blocks=3, filters=56, expand=1, kernel=3,
                           head="bilinear", head_dim=40, block="res", context=1),
    "small_res4": V3Config(name="small_res4", blocks=4, filters=56, expand=1, kernel=3,
                           head="bilinear", head_dim=40, block="res", context=1),
    # Criblage small v2 : vrai palier au-dessus de nano (0,64 à 1,13 ms sur le VPS),
    # tête de valeur élargie (8 canaux, 128 cachés) et contexte global au milieu du tronc.
    "small_res5_64_v1": V3Config(name="small_res5_64_v1", blocks=5, filters=64, expand=1, kernel=3,
                                 head="bilinear", head_dim=48, block="res", context=1),
    "small_res5_64": V3Config(name="small_res5_64", blocks=5, filters=64, expand=1, kernel=3,
                              head="bilinear", head_dim=48, block="res", context=1,
                              context_mid=True, value_channels=8, value_hidden=128),
    "small_res6_56": V3Config(name="small_res6_56", blocks=6, filters=56, expand=1, kernel=3,
                              head="bilinear", head_dim=40, block="res", context=1,
                              context_mid=True, value_channels=8, value_hidden=128),
    "small_res6_64": V3Config(name="small_res6_64", blocks=6, filters=64, expand=1, kernel=3,
                              head="bilinear", head_dim=48, block="res", context=1,
                              context_mid=True, value_channels=8, value_hidden=128),
    "small_res8_64": V3Config(name="small_res8_64", blocks=8, filters=64, expand=1, kernel=3,
                              head="bilinear", head_dim=48, block="res", context=1,
                              context_mid=True, value_channels=8, value_hidden=128),
    "small_ib6_64": V3Config(name="small_ib6_64", blocks=6, filters=64, expand=3, kernel=5,
                             head="bilinear", head_dim=48, block="ib", context=1,
                             context_mid=True, value_channels=8, value_hidden=128),
    # Palier « medium » : candidats mesurés le 06/12 (bench_arch, 1 cœur, min de 60 passes).
    # Recette du 02/12 : blocs res 3×3, contexte global au milieu du tronc, valeur 8 canaux.
    # La profondeur bat la largeur sur ce CPU : 12×64 = 57,6 Mop en 1,78 ms, là où
    # 10×72 = 60,8 Mop en 2,24 ms et 8×80 = 60,1 Mop en 1,90 ms.
    "m_res12_64": V3Config(name="m_res12_64", blocks=12, filters=64, expand=1, kernel=3,
                           head="bilinear", head_dim=48, block="res", context=1,
                           context_mid=True, value_channels=8, value_hidden=128),
    "m_res8_80": V3Config(name="m_res8_80", blocks=8, filters=80, expand=1, kernel=3,
                          head="bilinear", head_dim=48, block="res", context=1,
                          context_mid=True, value_channels=8, value_hidden=128),
    "m_res9_80": V3Config(name="m_res9_80", blocks=9, filters=80, expand=1, kernel=3,
                          head="bilinear", head_dim=56, block="res", context=1,
                          context_mid=True, value_channels=8, value_hidden=128),
    "large": V3Config(name="large", blocks=12, filters=112, expand=4, kernel=5,
                      head="bilinear", head_dim=64, context=2),
    # Palier « large » hors contrainte de temps : évaluation hors ligne, plafond 50 ms.
    "l_res16_128": V3Config(name="l_res16_128", blocks=16, filters=128, expand=1, kernel=3,
                            block="res", head="bilinear", head_dim=48, context=1,
                            context_mid=True, value_channels=8, value_hidden=128),
    "l_hyb_8res_2att_192": V3Config(name="l_hyb_8res_2att_192", blocks=8, filters=192, expand=1,
                                    kernel=3, block="res", head="bilinear", head_dim=48,
                                    context=1, context_mid=True, value_channels=8,
                                    value_hidden=128, vit_blocks=2, vit_heads=6, vit_patch=1),
    "l_vit_stem_d256_l8": V3Config(name="l_vit_stem_d256_l8", blocks=0, filters=256, expand=1,
                                   kernel=3, block="res", head="bilinear", head_dim=48,
                                   context=0, value_channels=8, value_hidden=128,
                                   vit_blocks=8, vit_heads=8, vit_patch=1),
    "l_vit16_d384_l10": V3Config(name="l_vit16_d384_l10", blocks=0, filters=384, expand=1,
                                 kernel=3, block="res", head="bilinear", head_dim=48,
                                 context=0, value_channels=8, value_hidden=128,
                                 vit_blocks=10, vit_heads=8, vit_patch=2),
}


def build_v3(name: str = "nano", **overrides) -> DebZeroV3:
    if name not in PRESETS:
        raise KeyError(f"modèle inconnu : {name!r} (connus : {sorted(PRESETS)})")
    cfg = V3Config(**{**PRESETS[name].__dict__, **overrides})
    return DebZeroV3(cfg)

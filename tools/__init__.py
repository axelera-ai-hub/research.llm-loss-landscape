from types import SimpleNamespace
from functools import partialmethod
import torch

torch.nn.Module.load_state_dict = partialmethod(
    torch.nn.Module.load_state_dict, strict=False
)

from . import nn, numerics


# Numerical format aliases
format = SimpleNamespace(
    SAME=numerics.Format.from_shorthand("SAME"),
    FLOAT32=numerics.Format.from_shorthand("FP[1|8|23,127](_N)"),
    FLOAT16=numerics.Format.from_shorthand("FP[1|5|10,15](FN)"),
    BFLOAT16=numerics.Format.from_shorthand("FP[1|8|7,127](FN)"),
    AFLOAT8=numerics.Format.from_shorthand("FP[1|4|3,7](_N)"),
    BFLOAT8=numerics.Format.from_shorthand("FP[1|5|2,15](_N)"),
    INT8=numerics.Format.from_shorthand("XP[8,0](CSN)"),
    INT6=numerics.Format.from_shorthand("XP[6,0](CSN)"),
    INT4=numerics.Format.from_shorthand("XP[4,0](CSN)"),
    INT3=numerics.Format.from_shorthand("XP[3,0](CSN)"),
    INT2=numerics.Format.from_shorthand("XP[2,0](CSN)"),
    MXFP8_E4M3K128=numerics.Format.from_shorthand("MXFP8[E4M3]{128}"),
    MXFP8_E4M3K64=numerics.Format.from_shorthand("MXFP8[E4M3]{64}"),
    MXFP8_E4M3K32=numerics.Format.from_shorthand("MXFP8[E4M3]{32}"),
    MXFP8_E5M2K128=numerics.Format.from_shorthand("MXFP8[E5M2]{128}"),
    MXFP8_E5M2K64=numerics.Format.from_shorthand("MXFP8[E5M2]{64}"),
    MXFP8_E5M2K32=numerics.Format.from_shorthand("MXFP8[E5M2]{32}"),
    MXFP6_E2M3K128=numerics.Format.from_shorthand("MXFP6[E2M3]{128}"),
    MXFP6_E2M3K64=numerics.Format.from_shorthand("MXFP6[E2M3]{64}"),
    MXFP6_E2M3K32=numerics.Format.from_shorthand("MXFP6[E2M3]{32}"),
    MXFP6_E3M2K128=numerics.Format.from_shorthand("MXFP6[E3M2]{128}"),
    MXFP6_E3M2K64=numerics.Format.from_shorthand("MXFP6[E3M2]{64}"),
    MXFP6_E3M2K32=numerics.Format.from_shorthand("MXFP6[E3M2]{32}"),
    MXFP4_E2M1K128=numerics.Format.from_shorthand("MXFP4[E2M1]{128}"),
    MXFP4_E2M1K64=numerics.Format.from_shorthand("MXFP4[E2M1]{64}"),
    MXFP4_E2M1K32=numerics.Format.from_shorthand("MXFP4[E2M1]{32}"),
    MXINT8_K128=numerics.Format.from_shorthand("MXINT8{128}"),
    MXINT8_K64=numerics.Format.from_shorthand("MXINT8{64}"),
    MXINT8_K32=numerics.Format.from_shorthand("MXINT8{32}"),
    MXINT6_K128=numerics.Format.from_shorthand("MXINT6{128}"),
    MXINT6_K64=numerics.Format.from_shorthand("MXINT6{64}"),
    MXINT6_K32=numerics.Format.from_shorthand("MXINT6{32}"),
    MXINT4_K128=numerics.Format.from_shorthand("MXINT4{128}"),
    MXINT4_K64=numerics.Format.from_shorthand("MXINT4{64}"),
    MXINT4_K32=numerics.Format.from_shorthand("MXINT4{32}"),
    MXINT3_K128=numerics.Format.from_shorthand("MXINT3{128}"),
    MXINT3_K64=numerics.Format.from_shorthand("MXINT3{64}"),
    MXINT3_K32=numerics.Format.from_shorthand("MXINT3{32}"),
    MXINT2_K128=numerics.Format.from_shorthand("MXINT2{128}"),
    MXINT2_K64=numerics.Format.from_shorthand("MXINT2{64}"),
    MXINT2_K32=numerics.Format.from_shorthand("MXINT2{32}"),
)

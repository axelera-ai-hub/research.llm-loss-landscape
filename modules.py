import math
import torch
import numpy as np
from typing import Optional
import transformers
import warnings
from contextlib import contextmanager
from tools.numerics import Same, CastTo, Format
from tools.numerics.observer import HistogramObserver


def _count_conv_flops(
    layer: torch.nn.modules.conv._ConvNd,
    _input: torch.Tensor,
    _output: torch.Tensor,
) -> int:
    r"""
    Taken from https://github.com/sovrasov/flops-counter.pytorch/blob/master/ptflops/pytorch_ops.py
    """
    batch_size = _input.shape[0]
    output_dims = list(_output.shape[2:])
    kernel_dims = list(layer.kernel_size)
    in_channels = layer.in_channels
    out_channels = layer.out_channels
    groups = layer.groups
    filters_per_channel = out_channels // groups
    conv_per_position_flops = (
        int(np.prod(kernel_dims)) * in_channels * filters_per_channel
    )
    active_elements_count = batch_size * int(np.prod(output_dims))
    return conv_per_position_flops * active_elements_count


def _count_linear_flops(
    layer: torch.nn.Linear,
    _input: torch.Tensor,
    _output: torch.Tensor,
) -> int:
    return int(np.prod(list(_input.shape))) * layer.out_features


def _count_hf_transformers_conv1d_flops(
    layer: transformers.pytorch_utils.Conv1D,
    _input: torch.Tensor,
    _output: torch.Tensor,
) -> int:
    return int(np.prod(list(_input.shape))) * layer.nf


class PerformanceProxyMixin:
    input_precision: float = 32.0
    flop_counter: Optional[int] = None
    flop_counter_enabled: bool = False
    last_input_shape: Optional[torch.Size] = None
    last_output_shape: Optional[torch.Size] = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def zero_flop_counter(self) -> None:
        self.flop_counter = 0

    def enable_flop_counter(self, state: bool = True) -> None:
        self.flop_counter_enabled = state
        if self.flop_counter_enabled and self.flop_counter is None:
            self.zero_flop_counter()

    def count_flops(
        self,
        _input: torch.Tensor,
        _output: torch.Tensor,
    ) -> None:
        if self.flop_counter is not None:
            self.last_input_shape = _input.shape
            self.last_output_shape = _output.shape
            if isinstance(self, torch.nn.modules.conv._ConvNd):
                self.flop_counter += _count_conv_flops(self, _input, _output)
            elif isinstance(self, torch.nn.Linear):
                self.flop_counter += _count_linear_flops(self, _input, _output)
            elif isinstance(self, transformers.pytorch_utils.Conv1D):
                self.flop_counter += _count_hf_transformers_conv1d_flops(
                    self, _input, _output
                )
            else:
                self.flop_counter = None
                warnings.warn(
                    f"cannot count flops of this kind of layer: {type(self)}",
                    RuntimeWarning,
                )

    def _has_weight(self) -> bool:
        return "weight" in [n for n, _ in self.named_parameters()]

    @property
    def weight_elem_count(self) -> Optional[float]:
        if self._has_weight():
            _n = float(self.weight.nelement())
            return _n
        else:
            return None

    @property
    def weight_size_in_bytes(self) -> Optional[float]:
        if self._has_weight():
            if self.weight_cast is not None:
                bytes_per_elem = (
                    self.weight.element_size()
                    if self.weight_cast.format.bytes_per_elem is None
                    else self.weight_cast.format.bytes_per_elem
                )
            return bytes_per_elem * self.weight_elem_count
        else:
            return None

    @property
    def flops(self) -> Optional[float]:
        _flops = self.flop_counter
        return _flops

    @property
    def bops(self) -> Optional[float]:
        _bops = self.flops
        if _bops is not None and self._has_weight():
            _bops *= self.input_precision * self.weight_precision
        return _bops

    @contextmanager
    def counting_flops(self, zero: bool = True) -> None:
        self.enable_flop_counter(True)
        if zero:
            self.zero_flop_counter()
        yield self
        self.enable_flop_counter(False)


class NumericalCastMixin:
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.align_boundary_dtype = False
        self.align_boundary_device = False
        self.infer_ch_axis()
        self.init_casts()

    def infer_ch_axis(self):
        if isinstance(
            self,
            (torch.nn.Linear,),
        ):
            self.ch_axis = -1
            self.win_ch_axis = -1
            self.wout_ch_axis = 0
        elif isinstance(
            self,
            (transformers.pytorch_utils.Conv1D,),
        ):
            self.ch_axis = -1
            self.win_ch_axis = 0
            self.wout_ch_axis = -1
        elif isinstance(
            self,
            (torch.nn.modules.conv._ConvNd,),
        ):
            self.ch_axis = 1
            self.win_ch_axis = 1
            self.wout_ch_axis = 2
        else:
            self.ch_axis = self.win_ch_axis = self.wout_ch_axis = None

    def init_casts(self) -> None:
        pnames = [n for n, _ in self.named_parameters()]
        self.weight_cast = (
            CastTo(ch_axis=self.wout_ch_axis) if "weight" in pnames else None
        )

    @staticmethod
    def _check_format_dim_consistency(format: Format, ch_axis: int) -> bool:
        return not format.blocked or format.block_dim == ch_axis

    def check_weight_format_dim_consistency(self) -> bool:
        _good = self.weight_cast is None or self._check_format_dim_consistency(
            self.weight_cast.format, self.win_ch_axis
        )
        if not _good:
            warnings.warn(
                f"layer's weight channel axis {self.win_ch_axis} might be inconsistent with format {self.weight_format}",
                RuntimeWarning,
            )
        return _good

    def check_format_dim_consistency(self) -> bool:
        return self.check_weight_format_dim_consistency()

    @property
    def weight_precision(self):
        return self.weight_cast.get_precision()

    @property
    def weight_format(self):
        return (self.weight_cast.format) if self.weight_cast is not None else None


class LayerReconstructionMixin:
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.obc = None

    def _has_weight(self) -> bool:
        return "weight" in [n for n, _ in self.named_parameters()]

    def set_weight_calibrator(
        self,
        observer_cls=HistogramObserver,
        qscheme_to_overload: Optional[torch.qscheme] = None,
        group_size=None,
    ):
        if self.weight_cast is not None:
            if qscheme_to_overload is not None:
                self.weight_cast.qscheme = qscheme_to_overload
                self.weight_cast.is_per_channel = (
                    torch.ao.quantization.utils.is_per_channel(qscheme_to_overload)
                )
            self.weight_cast.group_size = group_size if group_size else None
            if self.weight_cast.group_size:
                assert torch.ao.quantization.utils.is_per_tensor(
                    qscheme_to_overload
                ), "group quantization is to be used with per tensor quantization"
                group_num = math.ceil(
                    self.weight.shape[self.weight_cast.ch_axis] * 1.0 / group_size
                )
                self.weight_cast.activation_post_processes = [
                    observer_cls(
                        dtype=self.weight_cast.format,
                        qscheme=self.weight_cast.qscheme,
                        ch_axis=self.wout_ch_axis,
                    ).to(self.weight.device)
                    for i in range(group_num)
                ]
            self.weight_cast.activation_post_process = observer_cls(
                dtype=self.weight_cast.format,
                qscheme=self.weight_cast.qscheme,
                ch_axis=self.wout_ch_axis,
            ).to(self.weight.device)
        else:
            warnings.warn(
                "cannot set up weight calibration because of a lack of weight_cast",
                RuntimeWarning,
            )

    def enable_weight_calib(self, state: bool = True) -> None:
        if self._has_weight():
            if state:
                self.weight_cast.disable_fake_quant()
                self.weight_cast.enable_observer()
            else:
                self.weight_cast.enable_fake_quant()
                self.weight_cast.disable_observer()

    @contextmanager
    def calibrating_weight(self) -> None:
        self.enable_weight_calib(True)
        yield self
        self.enable_weight_calib(False)
        # if isinstance(self.weight_cast, GroupedCastTo):
        #     self.weight_cast.merge_quantizers()


class MyModule(
    PerformanceProxyMixin,
    LayerReconstructionMixin,
    NumericalCastMixin,
    torch.nn.Module,
):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def fold_weight_and_bias(self) -> None:
        with torch.no_grad():
            if self.weight_cast is not None and not isinstance(
                self.weight_cast.format, Same
            ):
                self.weight.data = self.weight_cast(self.weight.data)
                self.weight_cast = CastTo(format=Same())

    @property
    def weight_hypernet(self):
        def _weight_hypernet(_w):
            if self.weight_cast is not None:
                _w = self.weight_cast(_w)
            return _w

        return _weight_hypernet

    @property
    def _weight(self):
        return self.weight_hypernet(self.weight)

    def forward(self, input: torch.Tensor, *args, **kwags) -> torch.Tensor:
        _dtype, _device = input.dtype, input.device
        if hasattr(self, "weight") and self.weight is not None:
            weight_device = self.weight.device
            input = input.to(weight_device)
        if hasattr(self, "obc") and self.obc is not None:
            self.obc.measure_hessian(input)
        output = self._forward(input, *args, **kwags)
        if self.flop_counter_enabled:
            self.count_flops(input, output)
        if self.align_boundary_dtype:
            output = output.to(_dtype)
        if self.align_boundary_device:
            output = output.to(_device)
        return output

    def update_params_with_raw(self, raw: torch.nn.Module) -> None:
        state_dic = self.state_dict()
        for key, val in raw.state_dict().items():
            state_dic[key] = val.to(val.device)
        self.load_state_dict(state_dic, assign=True)
        # Inherit device from raw module
        for n, m in raw.named_parameters():
            device = "cuda" if torch.cuda.is_available() else "cpu"
            device = m.device if m.device != "cpu" else device
            setattr(self, n, torch.nn.Parameter(getattr(self, n).to(device)))
        # inherit some module attributes from raw module
        self.training = raw.training
        if hasattr(raw, "dtype"):
            self.dtype = raw.dtype


class MyLinear(MyModule, torch.nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, **kwargs)

    def _forward(self, _input: torch.Tensor) -> torch.Tensor:
        _weight = self._weight.to(_input.dtype)
        _bias = None if self.bias is None else self.bias.to(_input.dtype)
        _output = torch.nn.functional.linear(_input.to(_weight.device), _weight, _bias)
        return _output

    @staticmethod
    def from_raw(raw: torch.nn.Module) -> MyModule:
        if isinstance(raw, transformers.pytorch_utils.Conv1D):
            _layer = MyLinear(
                raw.weight.shape[0], raw.weight.shape[1], bias=raw.bias != None
            )
            _layer.weight.data = raw.weight.data.t()
            _layer.bias = raw.bias
        else:
            _layer = MyLinear(
                raw.in_features, raw.out_features, bias=raw.bias != None
            )
            # _layer.update_params_with_raw(raw)
            _layer.weight = raw.weight
            _layer.bias = raw.bias
        return _layer


if __name__ == "__main__":
    import torch
    from tools import format

    layer = MyLinear(3, 8)

    layer.weight_cast.set_format(format.INT4)
    layer.set_weight_calibrator(
        observer_cls=HistogramObserver,
        qscheme_to_overload=torch.per_tensor_symmetric,
    )

    with layer.calibrating_weight(), torch.no_grad():
        layer._weight

    breakpoint()
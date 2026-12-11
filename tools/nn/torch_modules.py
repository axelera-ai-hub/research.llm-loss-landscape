import torch
import transformers

from ..numerics import Same
from . import CustomModule


class Linear(CustomModule, torch.nn.Linear):
    r"""
    An extension of PyTorch's Linear layer to support CustomModule configurations.
    This module performs a linear transformation on the input data.

    Args:
        in_features (int): Size of each input sample.
        out_features (int): Size of each output sample.
        bias (bool, optional): If set to False, the layer will not learn an additive bias. Defaults to True.
        **kwargs: Additional keyword arguments inherited from CustomModule.

    Attributes:
        _weight (Tensor): The learnable weights of the module of shape (out_features, in_features).
        _bias (Tensor): The learnable bias of the module of shape (out_features).

    Methods:
        _forward (_input: Tensor) -> Tensor: Computes the forward pass of the linear layer.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, **kwargs)
        self.input_casts.input_cast.block_dim = -1
        self.weight_cast.block_dim = -1
        if self.bias_cast is not None:
            self.bias_cast.block_dim = -1

    def _forward(self, _input: torch.Tensor) -> torch.Tensor:
        _weight = self._weight.to(_input.dtype)
        _bias = None if self._bias is None else self._bias.to(_input.dtype)
        _output = torch.nn.functional.linear(_input, _weight, _bias)
        # if isinstance(self.accum_format, Same):
            # _weight = self._weight.to(_input.dtype)
            # _bias = None if self._bias is None else self._bias.to(_input.dtype)
            # _output = torch.nn.functional.linear(_input, _weight, _bias)
        # else:
        #     _weight = self._weight
        #     _product = self.accum_cast(
        #         torch.matmul(_input.to(_weight.dtype), _weight.t())
        #     )
        #     if self.bias is not None:
        #         _output = torch.add(_product, self._bias)
        #     else:
        #         _output = _product
        return _output

    @classmethod
    def from_raw(cls, raw: torch.nn.Module) -> CustomModule:
        if isinstance(raw, transformers.pytorch_utils.Conv1D):
            initial_dmx = cls(
                raw.weight.shape[0], raw.weight.shape[1], bias=raw.bias is not None
            )
            initial_dmx.weight.data = raw.weight.data.t()
            initial_dmx.bias = raw.bias
        else:
            initial_dmx = cls(
                raw.in_features, raw.out_features, bias=raw.bias is not None
            )
            initial_dmx.update_params_with_raw(raw)
        return initial_dmx

import torch


def apply_rotary(x: torch.Tensor, cos, sin):
    # Split the last feature axis; cos/sin broadcast over all leading batch/time/head axes.
    left, right = x.chunk(2, dim=-1)
    # rotate left and right halves using precomputed sin and cos
    # consider rotation matrix
    # [  cos  sin ] [ left  ]
    # [ -sin  cos ] [ right ]
    return torch.cat((left * cos + right * sin, right * cos - left * sin), dim=-1)

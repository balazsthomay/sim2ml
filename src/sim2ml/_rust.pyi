import numpy as np
import numpy.typing as npt

def build_edge_index(
    blocks: list[npt.NDArray[np.int64]],
    edge_defs: list[npt.NDArray[np.int64]],
) -> npt.NDArray[np.int64]: ...

def farthest_point_sampling(
    positions: npt.NDArray[np.float32],
    num_points: int,
) -> npt.NDArray[np.int64]: ...

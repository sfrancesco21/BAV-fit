from __future__ import annotations
from typing import Any, Dict, Optional
import torch
import numpy as np
#from src.utils import DataAttr #UNCOMMENT ONCE IN REPO


##### CAN DELETE ONCE IN REPO - START #####
from dataclasses import dataclass

@dataclass
class DataAttr:
    """Dataclass for neural process data with all six components."""

    xc: Optional[torch.Tensor] = None
    yc: Optional[torch.Tensor] = None
    xb: Optional[torch.Tensor] = None
    yb: Optional[torch.Tensor] = None
    xt: Optional[torch.Tensor] = None
    yt: Optional[torch.Tensor] = None
    
    def to(self, device):
        """Move all tensors to the specified device."""
        return DataAttr(
            xc=self.xc.to(device) if self.xc is not None else None,
            yc=self.yc.to(device) if self.yc is not None else None,
            xb=self.xb.to(device) if self.xb is not None else None,
            yb=self.yb.to(device) if self.yb is not None else None,
            xt=self.xt.to(device) if self.xt is not None else None,
            yt=self.yt.to(device) if self.yt is not None else None,
        )
##### CAN DELETE ONCE IN REPO - END #####



def load_mat(path: str, drop_meta: bool = True) -> Dict[str, Any]:
    """
    Load a MATLAB .mat file (v5/v7 or v7.3) into a Python dict.

    - For v5/v7 files, uses scipy.io.loadmat and converts MATLAB structs/cells
      into nested dicts/lists.
    - For v7.3 (HDF5) files, falls back to h5py and reads the group tree.

    Args:
        path: Path to the .mat file.
        drop_meta: Remove __header__, __version__, __globals__ keys (v5/v7 only).

    Returns:
        dict mapping variable names -> numpy arrays / lists / dicts.
    """
    import numpy as np

    # --- First try SciPy (v5/v7). Will error on v7.3 ---
    try:
        import scipy.io as sio

        data = sio.loadmat(
            path,
            squeeze_me=True,          # collapse singleton dimensions
            struct_as_record=False,   # legacy; ignored if simplify_cells=True
            simplify_cells=True       # convert structs->dicts, cells->lists
        )
        if drop_meta:
            for k in ("__header__", "__version__", "__globals__"):
                data.pop(k, None)
        return data

    except Exception:
        # --- Fallback for v7.3 (HDF5) ---
        import h5py

        def _read_h5(obj: Any) -> Any:
            if isinstance(obj, h5py.Dataset):
                val = obj[()]
                # Decode bytes to str if necessary
                if isinstance(val, bytes):
                    return val.decode("utf-8", errors="replace")
                return val
            elif isinstance(obj, h5py.Group):
                return {k: _read_h5(obj[k]) for k in obj.keys()}
            else:
                return obj

        with h5py.File(path, "r") as f:
            return {k: _read_h5(f[k]) for k in f.keys()}
        

def get_all_data(path: str, drop_meta: bool = True):

    # data: numpy array of shape (sbj, N, 5)
    data = load_mat(path, drop_meta)['BAV_data']
    
    x_parts, y_parts = [], []

    for sbj in range(len(data)):
        d = np.asarray(data[sbj], dtype=np.float32)      # ensure numeric (N, 5)
        if d.ndim != 2 or d.shape[1] != 5:
            raise ValueError(f"data[{sbj}] has shape {d.shape}, expected (N, 5).")

        y = d[:, 3:4]                                    # (N, 1)
        x = d[:, [4, 0, 1, 2]].copy()                    # (N, 4)
        x[:, 0] -= 1
        x[:, 1] -= 1

        x_parts.append(x)
        y_parts.append(y)

    # stack per subject -> (sbj, N, 4) and (sbj, N, 1)
    X = np.stack(x_parts, axis=0)
    Y = np.stack(y_parts, axis=0)

    x = torch.from_numpy(X)                              # torch.Size([sbj, N, 4])
    y = torch.from_numpy(Y)                              # torch.Size([sbj, N, 1])


    return x, y

def get_sbj_data(path: str, sbj:int, drop_meta: bool = True):

    # data: numpy array of shape (sbj, N, 5)
    data = load_mat(path, drop_meta)['BAV_data']
    
    d = np.asarray(data[sbj], dtype=np.float32)      # ensure numeric (N, 5)
    if d.ndim != 2 or d.shape[1] != 5:
        raise ValueError(f"data[{sbj}] has shape {d.shape}, expected (N, 5).")

    y = d[:, 3:4]                                    # (N, 1)
    x = d[:, [4, 0, 1, 2]].copy()                    # (N, 4)
    x[:, 0] -= 1
    x[:, 1] -= 1


    x = torch.from_numpy(x)                              # torch.Size([sbj, N, 4])
    y = torch.from_numpy(y)                              # torch.Size([sbj, N, 1])

    return x, y


    

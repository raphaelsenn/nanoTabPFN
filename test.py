from collections.abc import Iterator
from typing import TypedDict

import h5py
import torch
from torch.utils.data import DataLoader


class PriorBatch(TypedDict):
    x: torch.Tensor
    y: torch.Tensor
    train_test_split_index: int


class PriorDumpDataLoader(DataLoader):
    """DataLoader that loads synthetic prior data from an HDF5 dump.

    Args:
        filename (str): Path to the HDF5 file.
        num_steps (int): Number of batches per epoch.
        batch_size (int): Batch size.
        device (torch.device): Device to load tensors onto.
    """
    def __init__(self, filename: str, num_steps: int, batch_size: int) -> None:
        if num_steps < 0 or batch_size < 1:
            raise ValueError("num_steps must be nonnegative and batch_size positive") 

        self.filename = filename
        self.num_steps = num_steps
        self.batch_size = batch_size
        self._position = 0

        # NOTE: dump.keys() looks like:
        # <KeysViewHDF5 ['X', 'max_num_classes', 'num_datapoints', 'num_features', 'original_batch_size', 'problem_type', 'single_eval_pos', 'y']>
        with h5py.File(self.filename, "r") as dump:
            print(dump["X"].shape)
            self.num_tables = int(dump["X"].shape[0])
            self.max_num_classes = int(dump["max_num_classes"][0])

        if self.num_tables == 0:
            raise ValueError("The prior dump contains no tables")

    def __iter__(self) -> Iterator[PriorBatch]:
        with h5py.File(self.filename, "r") as dump:
            for _ in range(self.num_steps):
                end = min(self._position + self.batch_size, self.num_tables)
                rows = slice(self._position, end)
                self._position = end % self.num_tables

                num_features = int(dump["num_features"][rows].max())
                num_datapoints = int(dump["num_datapoints"][rows].max())
                split_indices = dump["single_eval_pos"][rows].reshape(-1)
                split_index = int(split_indices[0])

                batch = PriorBatch(
                    x=torch.from_numpy(dump["X"][rows, :num_datapoints, :num_features]),
                    y=torch.from_numpy(dump["y"][rows, :num_datapoints]),
                    train_test_split_index=split_index,
                )

                yield batch

    def __len__(self) -> int:
        return self.num_steps


if __name__ == "__main__":
    prior = PriorDumpDataLoader("300k_150x5_2.h5", num_steps=2500, batch_size=32)
    for batch in prior:
        x, y = batch["x"], batch["y"]
        print(x.shape, y.shape)
        break
    B, R, C, E = (64, 150, 100, 10)
    x = torch.randn(B, R, C, E)
    print(x.shape)
    out = x[:, 100:, -1, :]
    print(out.shape)
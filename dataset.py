import tarfile
import pickle
from typing import List, Union

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# =========================
# Dictionary keys
# =========================
key_num_cases_per_batch = b'num_cases_per_batch'
key_label_names = b'label_names'
key_num_vis = b'num_vis'
key_batch_label = b'batch_label'
key_labels = b'labels'
key_data = b'data'
key_filenames = b'filenames'

# =========================
# File paths
# =========================
path_basedir = "./cifar-10-batches-py"
path_data_meta = path_basedir + '/batches.meta'
path_data_batch = path_basedir + '/data_batch_'
path_test_batch = path_basedir + '/test_batch'


# =========================
# Extract tar file
# =========================
def untar(src: str, dst_dir: str) -> None:
    """Extract tar.gz file"""
    with tarfile.open(src) as fp:
        fp.extractall(dst_dir)


# =========================
# Load pickle file
# =========================
def unpickle(filepath: str) -> dict:
    """Load CIFAR-10 batch file"""
    with open(filepath, 'rb') as fo:
        data = pickle.load(fo, encoding='bytes')
    return data


# =========================
# Dataset Builder
# =========================
class DatasetBuilder:
    def __init__(self, filepath: str, image_shape: tuple):
        self.filepath = filepath
        self.image_shape = image_shape

        self.data_dict = unpickle(filepath)

        self.label_batch = self.data_dict[key_batch_label]
        self.labels = self.data_dict[key_labels]
        self.data = self.data_dict[key_data]
        self.filenames = self.data_dict[key_filenames]

        self.num_samples = len(self.labels)

    def build(self, data_meta: dict) -> pd.DataFrame:
        """Build dataset in DataFrame format"""

        labels_name_set = data_meta[key_label_names]
        labels_name_set = [name.decode('utf-8') for name in labels_name_set]

        data_list = self.data.reshape(
            (self.num_samples, *self.image_shape)
        ).astype(np.float32) / 255.0

        dataset = pd.DataFrame()
        dataset["label_batch"] = [self.label_batch.decode('utf-8')] * self.num_samples
        dataset["labels"] = self.labels
        dataset["labels_name"] = [labels_name_set[i] for i in self.labels]
        dataset["data"] = list(data_list)
        dataset["filenames"] = [fn.decode('utf-8') for fn in self.filenames]

        return dataset


# =========================
# PyTorch Dataset
# =========================
class CIFAR10Dataset(Dataset):
    def __init__(self, dataset: pd.DataFrame, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset.iloc[index]

        label = int(row["labels"])
        image = row["data"]
        filename = row["filenames"]

        if self.transform:
            image = self.transform(image)

        return image, label, filename


# =========================
# DataLoader
# =========================
def getDataLoader(
    train_dataIndex: Union[int, List[int]] = None,
    is_train_dataset: bool = True,
    batch_size: int = 32,
    shuffle: bool = True
) -> DataLoader:

    image_shape = (3, 32, 32)
    data_meta = unpickle(path_data_meta)

    if is_train_dataset:
        if isinstance(train_dataIndex, int):
            dataset = DatasetBuilder(
                path_data_batch + str(train_dataIndex),
                image_shape
            ).build(data_meta)

        elif isinstance(train_dataIndex, list):
            dataset_list = [
                DatasetBuilder(path_data_batch + str(i), image_shape).build(data_meta)
                for i in train_dataIndex
            ]
            dataset = pd.concat(dataset_list, ignore_index=True)

        else:
            raise TypeError("train_dataIndex must be int or list")

    else:
        dataset = DatasetBuilder(path_test_batch, image_shape).build(data_meta)

    dataset = CIFAR10Dataset(dataset)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# =========================
# Class names
# =========================
def getClassesName():
    data_meta = unpickle(path_data_meta)
    return [name.decode('utf-8') for name in data_meta[b'label_names']]
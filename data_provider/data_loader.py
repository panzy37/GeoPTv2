import os
import argparse
import matplotlib.pyplot as plt
import numpy as np
import torch
import random
from utils.aircraft_adaptation import apply_aircraft_surface_scalar
from utils.crash_enhancements import CrashTargetTransform
from utils.normalizer import (
    MaxAbsNormalizer,
    MinMaxNormalizer,
    UnitGaussianNormalizer,
    UnitTransformer,
)


class DrivAerML(object):
    def __init__(self, args):
        self.data_path = args.data_path
        self.data = os.listdir(args.data_path)
        self.batch_size = args.batch_size
        self.ntrain = args.ntrain
        self.ntest = args.ntest
        self.normalize = args.normalize
        self.norm_type = args.norm_type
        self.require_volume = bool(getattr(args, "drivaer_require_volume", 0))
        # Validate norm_type
        if self.norm_type not in [
            "UnitTransformer",
            "UnitGaussianNormalizer",
            "MaxAbsNormalizer",
            "MinMaxNormalizer",
        ]:
            raise ValueError(
                "Unsupported norm_type for crash dataset: "
                f"{self.norm_type}. Must be one of "
                "['UnitTransformer', 'UnitGaussianNormalizer', 'MaxAbsNormalizer', 'MinMaxNormalizer']."
            )

    def get_loader(self, full_mesh=False):
        data_list_x = []
        data_list_y = []
        data_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
                     28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 46, 47, 48, 49, 50, 51, 52, 54, 55,
                     56, 57, 58, 59, 61, 62, 63, 65, 66, 68, 69, 74, 75, 76, 77, 78, 85, 86, 87, 88, 89, 90, 91, 92, 93,
                     101, 102, 103, 104, 44, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 145, 146, 149, 150, 151,
                     152, 153, 154, 155, 156, 106, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
                     122, 123, 124, 125, 127, 128, 129, 130, 131, 132]
        if self.ntrain + self.ntest > len(data_list):
            raise ValueError(
                f"DrivAerML split asks for ntrain+ntest={self.ntrain + self.ntest}, "
                f"but only {len(data_list)} run ids are configured."
            )
        train_ids = data_list[:self.ntrain]
        test_ids = data_list[-self.ntest:] if self.ntest > 0 else []
        selected_ids = set(train_ids + test_ids)
        rng = np.random.default_rng(seed=0)
        for i in data_list:
            x = np.load(os.path.join(self.data_path, f"x_{i}.npy"))
            y_all = np.load(os.path.join(self.data_path, f"y_{i}.npy"))
            if x.shape[-1] != 7 or y_all.shape[-1] != 4 or x.shape[0] != y_all.shape[0]:
                raise ValueError(f"Bad DrivAerML shape for run_{i}: x={x.shape}, y={y_all.shape}")
            if full_mesh:
                y = y_all
            else:
                idx = rng.choice(x.shape[0], size=70000, replace=False)
                x = x[idx, :]
                y = y_all[idx, :]
            if i not in selected_ids:
                continue
            if self.require_volume:
                sdf = x[:, 3]
                volume_mask = np.abs(sdf) > 1e-12
                if not np.any(volume_mask):
                    raise ValueError(
                        f"Bad DrivAerML data for run_{i}: no volume points found. "
                        "Disable --drivaer_require_volume for paper-compatible surface-only runs."
                    )
                if np.max(np.abs(y[volume_mask, 1:4])) <= 1e-12:
                    raise ValueError(
                        f"Bad DrivAerML data for run_{i}: volume velocity labels are all zero."
                    )
            data_list_x.append(x)
            data_list_y.append(y)
        data_list_x = torch.tensor(np.array(data_list_x), dtype=torch.float)
        data_list_y = torch.tensor(np.array(data_list_y), dtype=torch.float)

        train_y = data_list_y[:self.ntrain, :, :]
        train_pos = data_list_x[:self.ntrain, :, :]
        train_cond = torch.ones_like(data_list_x[:self.ntrain, :1, :1])
        test_y = data_list_y[self.ntrain:, :, :]
        test_pos = data_list_x[self.ntrain:, :, :]
        test_cond = torch.ones_like(data_list_x[self.ntrain:, :1, :1])

        if self.normalize:
            # Use appropriate normalizer based on norm_type
            if self.norm_type == 'UnitTransformer':
                self.y_normalizer = UnitTransformer(train_y)
            elif self.norm_type == 'UnitGaussianNormalizer':
                self.y_normalizer = UnitGaussianNormalizer(train_y)

            train_y = self.y_normalizer.encode(train_y)
            self.y_normalizer.cuda()

        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(train_pos, train_pos, train_cond, train_y),
            batch_size=self.batch_size,
            shuffle=True)
        test_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(test_pos, test_pos, test_cond, test_y),
            batch_size=self.batch_size,
            shuffle=False)
        print("Dataloading is over.")
        return train_loader, test_loader, [train_y.shape[1]]


class NASA(object):
    def __init__(self, args):
        self.data_path = args.data_path
        self.data = os.listdir(args.data_path)
        self.batch_size = args.batch_size
        self.ntrain = args.ntrain
        self.ntest = args.ntest
        self.normalize = args.normalize
        self.norm_type = args.norm_type
        self.ntrain = args.ntrain
        self.ntest = args.ntest
        # Validate norm_type
        if self.norm_type not in [
            "UnitTransformer",
            "UnitGaussianNormalizer",
            "MaxAbsNormalizer",
            "MinMaxNormalizer",
        ]:
            raise ValueError(
                "Unsupported norm_type for crash dataset: "
                f"{self.norm_type}. Must be one of "
                "['UnitTransformer', 'UnitGaussianNormalizer', 'MaxAbsNormalizer', 'MinMaxNormalizer']."
            )

    def get_loader(self, full_mesh=False):
        train_pos = []
        train_y = []
        train_cond = []
        rng = np.random.default_rng(seed=0)
        for i in range(self.ntrain):
            cond = np.load(os.path.join(self.data_path, f"./train/cond_{i + 1}.npy"))
            x = np.load(os.path.join(self.data_path, f"./train/x_{i + 1}.npy"))
            if full_mesh:
                y = np.load(os.path.join(self.data_path, f"./train/y_{i + 1}.npy"))
            else:
                idx = rng.choice(x.shape[0], size=50000, replace=False)
                x = x[idx, :]
                y = np.load(os.path.join(self.data_path, f"./train/y_{i + 1}.npy"))[idx]
            train_pos.append(x)
            train_y.append(y)  # 105 50000
            train_cond.append(cond)  # 105 2
        train_pos = torch.tensor(np.array(train_pos), dtype=torch.float)
        train_cond = torch.tensor(np.array(train_cond), dtype=torch.float)[:, None, :]
        train_y = torch.tensor(np.array(train_y), dtype=torch.float)[:, :, None]

        test_pos = []
        test_y = []
        test_cond = []
        rng = np.random.default_rng(seed=0)
        for i in range(self.ntest):
            cond = np.load(os.path.join(self.data_path, f"./test/cond_{i + 1}.npy"))
            x = np.load(os.path.join(self.data_path, f"./test/x_{i + 1}.npy"))
            if full_mesh:
                y = np.load(os.path.join(self.data_path, f"./test/y_{i + 1}.npy"))
            else:
                idx = rng.choice(x.shape[0], size=50000, replace=False)
                x = x[idx, :]
                y = np.load(os.path.join(self.data_path, f"./test/y_{i + 1}.npy"))[idx]
            test_pos.append(x)
            test_y.append(y)  # 105 50000
            test_cond.append(cond)  # 105 2
        test_pos = torch.tensor(np.array(test_pos), dtype=torch.float)
        test_cond = torch.tensor(np.array(test_cond), dtype=torch.float)[:, None, :]
        test_y = torch.tensor(np.array(test_y), dtype=torch.float)[:, :, None]
        print(train_pos.shape, train_y.shape, test_pos.shape, test_y.shape)

        if self.normalize:
            # Use appropriate normalizer based on norm_type
            if self.norm_type == 'UnitTransformer':
                self.y_normalizer = UnitTransformer(train_y)
            elif self.norm_type == 'UnitGaussianNormalizer':
                self.y_normalizer = UnitGaussianNormalizer(train_y)

            train_y = self.y_normalizer.encode(train_y)
            self.y_normalizer.cuda()

        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(train_pos, train_pos, train_cond, train_y),
            batch_size=self.batch_size,
            shuffle=True)
        test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(test_pos, test_pos, test_cond, test_y),
                                                  batch_size=self.batch_size,
                                                  shuffle=False)
        print("Dataloading is over.")
        return train_loader, test_loader, [train_y.shape[1]]


class AirCraft(object):
    def __init__(self, args):
        self.data_path = args.data_path
        self.data = os.listdir(args.data_path)
        self.batch_size = args.batch_size
        self.ntrain = args.ntrain
        self.ntest = args.ntest
        self.normalize = args.normalize
        self.norm_type = args.norm_type
        self.surface_scalar = getattr(args, 'aircraft_surface_scalar', 'none')
        self.streamwise_scale = getattr(args, 'aircraft_streamwise_scale', 1.0)

        # Validate norm_type
        if self.norm_type not in [
            "UnitTransformer",
            "UnitGaussianNormalizer",
            "MaxAbsNormalizer",
            "MinMaxNormalizer",
        ]:
            raise ValueError(
                "Unsupported norm_type for crash dataset: "
                f"{self.norm_type}. Must be one of "
                "['UnitTransformer', 'UnitGaussianNormalizer', 'MaxAbsNormalizer', 'MinMaxNormalizer']."
            )

    def get_loader(self, full_mesh=False):
        print("loading aircraft...")
        data_x = []
        data_y = []
        data_cond = []
        rng = np.random.default_rng(seed=0)
        for i in range(150):
            if full_mesh:
                x = np.load(os.path.join(self.data_path, f"x_{i}.npy"))
                y = np.load(os.path.join(self.data_path, f"y_{i}.npy"))[:, :]
            else:
                x = np.load(os.path.join(self.data_path, f"x_{i}.npy"))
                idx = rng.choice(x.shape[0], size=30000, replace=False)
                x = x[idx, :]
                y = np.load(os.path.join(self.data_path, f"y_{i}.npy"))[idx, :]
            x = apply_aircraft_surface_scalar(
                x,
                mode=self.surface_scalar,
                scale=self.streamwise_scale,
            )
            cond = np.load(os.path.join(self.data_path, f"cond_{i}.npy"))
            data_x.append(x)
            data_y.append(y)
            data_cond.append(cond)
        print("finished aircraft...")
        train_pos = torch.tensor(np.array(data_x[:self.ntrain]), dtype=torch.float)
        train_y = torch.tensor(np.array(data_y[:self.ntrain]), dtype=torch.float)
        train_cond = torch.tensor(np.array(data_cond[:self.ntrain]), dtype=torch.float)[:, None, :]

        test_pos = torch.tensor(np.array(data_x[-self.ntest:]), dtype=torch.float)
        test_y = torch.tensor(np.array(data_y[-self.ntest:]), dtype=torch.float)
        test_cond = torch.tensor(np.array(data_cond[-self.ntest:]), dtype=torch.float)[:, None, :]

        print(train_pos.shape, train_y.shape, train_cond.shape, test_pos.shape, test_y.shape, test_cond.shape)

        if self.normalize:
            # Use appropriate normalizer based on norm_type
            if self.norm_type == 'UnitTransformer':
                self.y_normalizer = UnitTransformer(train_y)
            elif self.norm_type == 'UnitGaussianNormalizer':
                self.y_normalizer = UnitGaussianNormalizer(train_y)

            train_y = self.y_normalizer.encode(train_y)
            self.y_normalizer.cuda()

        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(train_pos, train_pos, train_cond, train_y),
            batch_size=self.batch_size,
            shuffle=True)
        test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(test_pos, test_pos, test_cond, test_y),
                                                  batch_size=self.batch_size,
                                                  shuffle=False)
        print("Dataloading is over.")
        return train_loader, test_loader, [train_y.shape[1]]


class DTCHull(object):
    def __init__(self, args):
        self.data_path = args.data_path
        self.data = os.listdir(args.data_path)
        self.batch_size = args.batch_size
        self.ntrain = args.ntrain
        self.ntest = args.ntest
        self.normalize = args.normalize
        self.norm_type = args.norm_type

        # Validate norm_type
        if self.norm_type not in [
            "UnitTransformer",
            "UnitGaussianNormalizer",
            "MaxAbsNormalizer",
            "MinMaxNormalizer",
        ]:
            raise ValueError(
                "Unsupported norm_type for crash dataset: "
                f"{self.norm_type}. Must be one of "
                "['UnitTransformer', 'UnitGaussianNormalizer', 'MaxAbsNormalizer', 'MinMaxNormalizer']."
            )

    def get_loader(self, full_mesh=False):
        print("loading hull dataset...")
        data_x = []
        data_y = []
        data_cond = []
        rng = np.random.default_rng(seed=0)
        for i in range(130):
            if i in [102, 104, 107, 108, 110, 114, 122, 123, 127, 129]:  # avoid broken files
                continue
            x = np.load(os.path.join(self.data_path, f"x_{i + 1}.npy"))
            if full_mesh:
                y = np.load(os.path.join(self.data_path, f"y_{i + 1}.npy"))
            else:
                x = np.load(os.path.join(self.data_path, f"x_{i + 1}.npy"))
                idx = rng.choice(x.shape[0], size=80000, replace=False)
                x = x[idx, :]
                y = np.load(os.path.join(self.data_path, f"y_{i + 1}.npy"))[idx, :]
            if x.shape[0] > 200000:
                x = x[-229000:, :]
                y = y[-229000:, :]
            cond = np.load(os.path.join(self.data_path, f"cond_{i + 1}.npy"))
            data_x.append(x)
            data_y.append(y)
            data_cond.append(cond)
        print("finished hull...")
        train_pos = torch.tensor(np.array(data_x[:self.ntrain]), dtype=torch.float)
        train_y = torch.tensor(np.array(data_y[:self.ntrain]), dtype=torch.float)
        train_cond = torch.tensor(np.array(data_cond[:self.ntrain]), dtype=torch.float)[:, None]
        test_pos = torch.tensor(np.array(data_x[-self.ntest:]), dtype=torch.float)
        test_y = torch.tensor(np.array(data_y[-self.ntest:]), dtype=torch.float)
        test_cond = torch.tensor(np.array(data_cond[-self.ntest:]), dtype=torch.float)[:, None]

        print(train_pos.shape, train_y.shape, train_cond.shape, test_pos.shape, test_y.shape, test_cond.shape)

        if self.normalize:
            # Use appropriate normalizer based on norm_type
            if self.norm_type == 'UnitTransformer':
                self.y_normalizer = UnitTransformer(train_y)
            elif self.norm_type == 'UnitGaussianNormalizer':
                self.y_normalizer = UnitGaussianNormalizer(train_y)

            train_y = self.y_normalizer.encode(train_y)
            self.y_normalizer.cuda()

        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(train_pos, train_pos, train_cond, train_y),
            batch_size=self.batch_size,
            shuffle=True)
        test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(test_pos, test_pos, test_cond, test_y),
                                                  batch_size=self.batch_size,
                                                  shuffle=False)
        print("Dataloading is over.")
        return train_loader, test_loader, [train_y.shape[1]]


class CrashMultiViewTensorDataset(torch.utils.data.Dataset):
    def __init__(self, pos, cond, y, online_resample=False, online_cycle_shift=37123):
        if pos.ndim != 4 or y.ndim != 4:
            raise ValueError("Crash multi-view tensors must have shape [cases, views, points, channels].")
        if pos.shape[:3] != y.shape[:3]:
            raise ValueError(f"Crash multi-view position/label shapes disagree: {pos.shape} vs {y.shape}.")
        self.pos = pos
        self.cond = cond
        self.y = y
        self.epoch = 0
        self.online_resample = bool(online_resample)
        self.online_cycle_shift = int(online_cycle_shift)
        self.tensors = (pos, pos, cond, y)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.pos.shape[0]

    def __getitem__(self, case_idx):
        if self.online_resample:
            points_per_view = self.pos.shape[2]
            total_points = self.pos.shape[1] * points_per_view
            cycle = self.epoch // 8
            slot = self.epoch % 8
            start = (
                slot * points_per_view
                + cycle * self.online_cycle_shift
                + int(case_idx) * 7919
            ) % total_points
            stop = start + points_per_view
            flat_pos = self.pos[case_idx].reshape(total_points, self.pos.shape[-1])
            flat_y = self.y[case_idx].reshape(total_points, self.y.shape[-1])
            if stop <= total_points:
                pos = flat_pos[start:stop]
                y = flat_y[start:stop]
            else:
                wrap = stop - total_points
                pos = torch.cat((flat_pos[start:], flat_pos[:wrap]), dim=0)
                y = torch.cat((flat_y[start:], flat_y[:wrap]), dim=0)
            return pos, pos, self.cond[case_idx], y
        view_idx = (self.epoch + int(case_idx)) % self.pos.shape[1]
        pos = self.pos[case_idx, view_idx]
        return pos, pos, self.cond[case_idx], self.y[case_idx, view_idx]


class Car_Crash(object):
    def __init__(self, args):
        self.data_path = args.data_path
        self.data = os.listdir(args.data_path)
        self.batch_size = args.batch_size
        self.ntrain = args.ntrain
        self.ntest = args.ntest
        self.normalize = args.normalize
        self.norm_type = args.norm_type

        # Validate norm_type
        if self.norm_type not in [
            "UnitTransformer",
            "UnitGaussianNormalizer",
            "MaxAbsNormalizer",
            "MinMaxNormalizer",
        ]:
            raise ValueError(
                "Unsupported norm_type for crash dataset: "
                f"{self.norm_type}. Must be one of "
                "['UnitTransformer', 'UnitGaussianNormalizer', 'MaxAbsNormalizer', 'MinMaxNormalizer']."
            )
        self.sampling_mode = getattr(args, "crash_sampling_mode", "random")
        self.sample_size = int(getattr(args, "crash_sampling_size", 100000))
        self.sampling_hotspot_quantile = float(getattr(args, "crash_sampling_hotspot_quantile", 0.95))
        self.sampling_focus_ratio = float(getattr(args, "crash_sampling_focus_ratio", 0.7))
        self.dynamic_sampling = bool(getattr(args, "crash_dynamic_sampling", 0))
        self.dynamic_views = max(1, int(getattr(args, "crash_dynamic_views", 8)))
        self.online_resample = bool(getattr(args, "crash_online_resample", 0))
        self.online_cycle_shift = int(getattr(args, "crash_online_cycle_shift", 37123))
        if self.online_resample and not self.dynamic_sampling:
            raise ValueError("crash_online_resample requires crash_dynamic_sampling=1.")
        self.sampling_spatial_ratio = float(getattr(args, "crash_sampling_spatial_ratio", 0.5))
        self.sampling_stratified_hotspot_ratio = float(
            getattr(args, "crash_sampling_stratified_hotspot_ratio", 0.25)
        )
        self.sampling_grid_resolution = max(2, int(getattr(args, "crash_sampling_grid_resolution", 64)))
        self.target_transform = CrashTargetTransform(
            mode=getattr(args, "crash_target_transform", "none"),
            eps=getattr(args, "crash_target_eps", 1e-6),
        )
        self.target_transform_applied_to_train = self.target_transform.mode != "none"
        self.target_transform_applied_to_test = False

    def get_loader(self, full_mesh=False):
        print("loading crash dataset...")
        data_x = []
        data_y = []
        data_cond = []
        rng = np.random.default_rng(seed=0)
        for i in range(130):
            x = np.load(os.path.join(self.data_path, f"x_{i}.npy"))
            y_full = np.load(os.path.join(self.data_path, f"y_{i}.npy"))[:, :]
            if full_mesh:
                x = np.concatenate((x[:, :3], np.zeros((x.shape[0], 1)), x[:, -3:]), axis=-1)
                y = y_full
            else:
                if i < self.ntrain:
                    if self.dynamic_sampling:
                        view_indices = self._select_dynamic_view_indices(x, y_full, rng)
                        x = np.stack(
                            [
                                np.concatenate(
                                    (x[idx, :3], np.zeros((idx.shape[0], 1)), x[idx, -3:]),
                                    axis=-1,
                                )
                                for idx in view_indices
                            ],
                            axis=0,
                        )
                        y = np.stack([y_full[idx, :] for idx in view_indices], axis=0)
                        idx = None
                    else:
                        idx = self._select_sample_indices(x, y_full, rng)
                else:
                    sample_size = min(self.sample_size, x.shape[0])
                    idx = rng.choice(x.shape[0], size=sample_size, replace=False)
                if idx is not None:
                    x = np.concatenate((x[idx, :3], np.zeros((idx.shape[0], 1)), x[idx, -3:]), axis=-1)
                    y = y_full[idx, :]
            cond = np.load(os.path.join(self.data_path, f"cond_{i}.npy"))
            data_x.append(x)
            data_y.append(y)
            data_cond.append(cond)
        print("finished crash...")
        train_pos = torch.tensor(np.array(data_x[:self.ntrain]), dtype=torch.float)
        train_y = torch.tensor(np.array(data_y[:self.ntrain]), dtype=torch.float)
        train_cond = torch.tensor(np.array(data_cond[:self.ntrain]), dtype=torch.float)[:, None]

        test_pos = torch.tensor(np.array(data_x[-self.ntest:]), dtype=torch.float)
        test_y = torch.tensor(np.array(data_y[-self.ntest:]), dtype=torch.float)
        test_cond = torch.tensor(np.array(data_cond[-self.ntest:]), dtype=torch.float)[:, None]

        print(train_pos.shape, train_y.shape, train_cond.shape, test_pos.shape, test_y.shape, test_cond.shape)

        if self.target_transform.mode != "none":
            train_y = self.target_transform.encode(train_y)

        if self.normalize:
            normalizer_source = train_y.reshape(train_y.shape[0], -1, train_y.shape[-1])
            if self.norm_type == 'UnitTransformer':
                self.y_normalizer = UnitTransformer(normalizer_source)
            elif self.norm_type == 'UnitGaussianNormalizer':
                self.y_normalizer = UnitGaussianNormalizer(normalizer_source)
            elif self.norm_type == 'MaxAbsNormalizer':
                self.y_normalizer = MaxAbsNormalizer(normalizer_source)
            elif self.norm_type == 'MinMaxNormalizer':
                self.y_normalizer = MinMaxNormalizer(normalizer_source)
            else:
                raise ValueError(f"Unsupported crash norm_type: {self.norm_type}")

            train_y = self.y_normalizer.encode(train_y)
            self.y_normalizer.cuda()
            if hasattr(self.y_normalizer, "mean"):
                print(self.y_normalizer.mean)
            if hasattr(self.y_normalizer, "std"):
                print(self.y_normalizer.std)
            if hasattr(self.y_normalizer, "min"):
                print(self.y_normalizer.min)
            if hasattr(self.y_normalizer, "max"):
                print(self.y_normalizer.max)
            if hasattr(self.y_normalizer, "scale"):
                print(self.y_normalizer.scale)

        if self.dynamic_sampling and not full_mesh:
            train_dataset = CrashMultiViewTensorDataset(
                train_pos,
                train_cond,
                train_y,
                online_resample=self.online_resample,
                online_cycle_shift=self.online_cycle_shift,
            )
        else:
            train_dataset = torch.utils.data.TensorDataset(train_pos, train_pos, train_cond, train_y)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True)
        test_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(test_pos, test_pos, test_cond, test_y),
            batch_size=self.batch_size,
            shuffle=False)
        print("Dataloading is over.")
        return train_loader, test_loader, [train_y.shape[-2]]

    def _select_dynamic_view_indices(self, x, y, rng):
        num_points = y.shape[0]
        sample_size = min(self.sample_size, num_points)
        if self.sampling_mode != "random":
            return [self._select_sample_indices(x, y, rng) for _ in range(self.dynamic_views)]
        permutation = rng.permutation(num_points)
        views = []
        for view_idx in range(self.dynamic_views):
            start = (view_idx * sample_size) % num_points
            stop = start + sample_size
            if stop <= num_points:
                indices = permutation[start:stop]
            else:
                indices = np.concatenate((permutation[start:], permutation[: stop - num_points]))
            views.append(indices)
        return views

    def _select_sample_indices(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        num_points = y.shape[0]
        sample_size = min(self.sample_size, num_points)
        if self.sampling_mode == "random":
            return rng.choice(num_points, size=sample_size, replace=False)
        if self.sampling_mode == "spatial_hotspot":
            return self._select_spatial_hotspot_indices(x, y, rng, sample_size)
        if self.sampling_mode != "hotspot_mix":
            raise ValueError(f"Unsupported crash_sampling_mode: {self.sampling_mode}")

        y_flat = y.reshape(-1)
        hotspot_thr = np.quantile(y_flat, self.sampling_hotspot_quantile)
        hotspot_idx = np.where(y_flat >= hotspot_thr)[0]
        if hotspot_idx.size == 0:
            return rng.choice(num_points, size=sample_size, replace=False)

        focus_count = int(round(sample_size * self.sampling_focus_ratio))
        focus_count = max(1, min(sample_size, focus_count))
        random_count = sample_size - focus_count

        if hotspot_idx.size <= focus_count:
            focus_pick = hotspot_idx
        else:
            focus_pick = rng.choice(hotspot_idx, size=focus_count, replace=False)

        remaining_mask = np.ones(num_points, dtype=bool)
        remaining_mask[focus_pick] = False
        remaining_idx = np.where(remaining_mask)[0]
        if random_count > 0:
            if remaining_idx.size <= random_count:
                random_pick = remaining_idx
            else:
                random_pick = rng.choice(remaining_idx, size=random_count, replace=False)
            picked = np.concatenate([focus_pick, random_pick], axis=0)
        else:
            picked = focus_pick

        if picked.shape[0] < sample_size:
            need = sample_size - picked.shape[0]
            extra_pool = np.setdiff1d(np.arange(num_points), picked, assume_unique=False)
            if extra_pool.size > 0:
                extra = rng.choice(extra_pool, size=min(need, extra_pool.size), replace=False)
                picked = np.concatenate([picked, extra], axis=0)
        return picked

    def _select_spatial_hotspot_indices(self, x, y, rng, sample_size):
        num_points = y.shape[0]
        spatial_count = int(round(sample_size * self.sampling_spatial_ratio))
        hotspot_count = int(round(sample_size * self.sampling_stratified_hotspot_ratio))
        if spatial_count < 0 or hotspot_count < 0 or spatial_count + hotspot_count > sample_size:
            raise ValueError("Crash spatial/hotspot sampling ratios must be nonnegative and sum to at most 1.")

        xyz = np.asarray(x[:, :3], dtype=np.float64)
        xyz_min = xyz.min(axis=0, keepdims=True)
        xyz_span = np.maximum(xyz.max(axis=0, keepdims=True) - xyz_min, 1e-12)
        grid = np.floor((xyz - xyz_min) / xyz_span * self.sampling_grid_resolution).astype(np.int64)
        grid = np.clip(grid, 0, self.sampling_grid_resolution - 1)
        cell_id = (
            grid[:, 0]
            + self.sampling_grid_resolution * grid[:, 1]
            + (self.sampling_grid_resolution ** 2) * grid[:, 2]
        )
        shuffled = rng.permutation(num_points)
        _, first_positions = np.unique(cell_id[shuffled], return_index=True)
        representatives = shuffled[first_positions]
        if representatives.size > spatial_count:
            spatial_pick = rng.choice(representatives, size=spatial_count, replace=False)
        else:
            spatial_pick = representatives

        selected = np.zeros(num_points, dtype=bool)
        selected[spatial_pick] = True
        threshold = np.quantile(y.reshape(-1), self.sampling_hotspot_quantile)
        hotspot_pool = np.flatnonzero((y.reshape(-1) >= threshold) & ~selected)
        hotspot_take = min(hotspot_count, hotspot_pool.size)
        hotspot_pick = (
            rng.choice(hotspot_pool, size=hotspot_take, replace=False)
            if hotspot_take > 0
            else np.empty(0, dtype=np.int64)
        )
        selected[hotspot_pick] = True

        picked = np.concatenate((spatial_pick, hotspot_pick))
        remaining_count = sample_size - picked.size
        if remaining_count > 0:
            remaining_pool = np.flatnonzero(~selected)
            random_pick = rng.choice(remaining_pool, size=remaining_count, replace=False)
            picked = np.concatenate((picked, random_pick))
        rng.shuffle(picked)
        return picked

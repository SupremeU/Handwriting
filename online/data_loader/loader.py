import random
from torch.utils.data import Dataset
import os
import torch
import numpy as np
import pickle
from torchvision import transforms
from utils.util import corrds2xys
import glob
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
import json
from parse_config import cfg
from pathlib import Path

transform_data = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean = (0.5), std = (0.5))
])


def _open_generated_lmdb(path):
    import lmdb

    return lmdb.open(
        path, max_readers=64, readonly=True, lock=False,
        readahead=False, meminit=False,
    )


class ScriptDataset(Dataset):
    def __init__(self, training=True):
        self.training = training
        self.num_sample = cfg.data_loader.num_samples * (2 if training else 1)
        self.pkl_path = Path(cfg.data_loader.data_dir)
        split = "train" if training else "test"
        self.traj_path = self.pkl_path / f"{split}_traj"
        self.img_path = self.pkl_path / f"{split}_img"

        with (self.pkl_path / "character.pkl").open("rb") as file:
            self.all_character = pickle.load(file)
        self.character_set = set(self.all_character)
        self.character_to_id = {
            character: index for index, character in enumerate(self.all_character)
        }

        with (self.pkl_path / "component.json").open(encoding="utf-8") as file:
            self.components = json.load(file)
        with (self.pkl_path / "component_to_chars.json").open(
            encoding="utf-8"
        ) as file:
            self.component_to_chars = json.load(file)

        self.all_img_path = {
            path.stem: path for path in self.img_path.glob("*.pkl")
        }
        numeric_writer_ids = {
            int(writer) for writer in self.all_img_path if writer.isdigit()
        }
        next_writer_id = max(numeric_writer_ids, default=-1) + 1
        self.writer_ids = {}
        for writer in sorted(self.all_img_path):
            if writer.isdigit():
                self.writer_ids[writer] = int(writer)
            else:
                self.writer_ids[writer] = next_writer_id
                next_writer_id += 1

        self.traj_list = []
        for path in self.traj_path.glob("*.pkl"):
            with path.open("rb") as file:
                trajectories = pickle.load(file)
            self.traj_list.extend(
                (path.stem, character, trajectory)
                for character, trajectory in trajectories.items()
            )

        random.shuffle(self.traj_list)

    def __getitem__(self, index):
        writer, char, traj = self.traj_list[index]
        traj = traj.copy()
        traj[1:, :2] -= traj[:-1, :2]
        components = self.components.get(char, ())
        component_samples = [
            self.component_to_chars[component]
            for component in components
            if component in self.component_to_chars
        ]
        samples_per_component = self.num_sample // max(
            len(component_samples), 1
        )
        selected = set()
        for samples in component_samples:
            selected.update(
                random.sample(
                    samples, min(samples_per_component, len(samples))
                )
            )

        with self.all_img_path[writer].open("rb") as file:
            writer_imgs = pickle.load(file)

        selected = {
            character
            for character in selected
            if character in writer_imgs
            and character != char
            and character in self.character_set
        }
        available = list(
            (set(writer_imgs) & self.character_set) - selected - {char}
        )
        selected.update(
            random.sample(available, self.num_sample - len(selected))
        )
        style_chars = list(selected)
        style_imgs = np.stack(
            [writer_imgs[character] for character in style_chars]
        ).astype(np.float32)
        style_imgs = torch.from_numpy(style_imgs[:, None] / 255.0)

        return {
            "traj": torch.from_numpy(traj[1:]).float(),
            "char_id": torch.tensor(
                self.character_to_id[char], dtype=torch.long
            ),
            "writer_id": torch.tensor(
                self.writer_ids[writer], dtype=torch.long
            ),
            "style_imgs": style_imgs,
            "style_char": style_chars,
            "char": char,
        }

    def __len__(self):
        return len(self.traj_list)

    def collate_fn(self, batch):
        trajectories = [item["traj"] for item in batch]
        lengths = torch.tensor(
            [trajectory.shape[0] for trajectory in trajectories],
            dtype=torch.long,
        )
        padded = pad_sequence(trajectories, batch_first=True)
        for index, length in enumerate(lengths):
            padded[index, length:, -1] = 1
        return {
            "traj": padded,
            "traj_len": lengths,
            "char_id": torch.stack([item["char_id"] for item in batch]),
            "writer_id": torch.stack(
                [item["writer_id"] for item in batch]
            ),
            "style_imgs": torch.stack(
                [item["style_imgs"] for item in batch]
            ),
            "char": [item["char"] for item in batch],
            "style_char": [item["style_char"] for item in batch],
        }


def _gb2312_level1_characters():
    characters = []
    for high in range(0xB0, 0xD8):
        for low in range(0xA1, 0xFF):
            if high == 0xD7 and low > 0xF9:
                break
            characters.append(bytes([high, low]).decode("gb2312"))
    return characters


class EvaluationGridDataset(Dataset):
    """Deterministic 60-writer by 3755-character metric generation grid."""

    def __init__(self):
        self.num_sample = cfg.data_loader.num_samples
        self.root = Path(cfg.data_loader.data_dir)
        self.img_path = self.root / "test_img"
        self.traj_path = self.root / "test_traj"
        self.all_character = _gb2312_level1_characters()
        self.character_to_id = {
            character: index
            for index, character in enumerate(self.all_character)
        }

        image_paths = {
            int(path.stem): path
            for path in self.img_path.glob("*.pkl")
            if path.stem.isdigit()
        }
        expected_writers = set(range(60))
        if set(image_paths) != expected_writers:
            missing = sorted(expected_writers - set(image_paths))
            unexpected = sorted(set(image_paths) - expected_writers)
            raise ValueError(
                "Metric grid requires test writers 0..59: "
                f"missing={missing}, unexpected={unexpected}"
            )
        self.writer_ids = tuple(range(60))
        self.image_paths = image_paths
        self.trajectory_paths = {
            int(path.stem): path
            for path in self.traj_path.glob("*.pkl")
            if path.stem.isdigit()
        }

        self.style_orders = {}
        for writer_id in self.writer_ids:
            with self.image_paths[writer_id].open("rb") as file:
                writer_images = pickle.load(file)
            available = sorted(
                set(writer_images).intersection(self.character_to_id)
            )
            if len(available) <= self.num_sample:
                raise ValueError(
                    f"Writer {writer_id} has only {len(available)} style "
                    f"images; need more than {self.num_sample}"
                )
            rng = random.Random(cfg.train.seed + writer_id * 100003)
            rng.shuffle(available)
            self.style_orders[writer_id] = available

        self._cached_writer_id = None
        self._cached_images = None
        self._cached_trajectories = None
        self._cached_style_inputs = {}

    def __len__(self):
        return len(self.writer_ids) * len(self.all_character)

    def _load_writer(self, writer_id):
        if writer_id == self._cached_writer_id:
            return
        with self.image_paths[writer_id].open("rb") as file:
            self._cached_images = pickle.load(file)
        trajectory_path = self.trajectory_paths.get(writer_id)
        if trajectory_path is None:
            self._cached_trajectories = {}
        else:
            with trajectory_path.open("rb") as file:
                self._cached_trajectories = pickle.load(file)
        self._cached_writer_id = writer_id
        self._cached_style_inputs = {}

    def _style_inputs(self, writer_id, character):
        leading = self.style_orders[writer_id][: self.num_sample]
        cache_key = character if character in leading else None
        cached = self._cached_style_inputs.get(cache_key)
        if cached is not None:
            return cached
        style_characters = [
            candidate
            for candidate in self.style_orders[writer_id]
            if candidate != character
        ][: self.num_sample]
        style_images = np.stack(
            [self._cached_images[item] for item in style_characters]
        ).astype(np.float32)
        result = (
            torch.from_numpy(style_images[:, None] / 255.0),
            style_characters,
        )
        self._cached_style_inputs[cache_key] = result
        return result

    def __getitem__(self, index):
        characters_per_writer = len(self.all_character)
        writer_id = self.writer_ids[index // characters_per_writer]
        character_id = index % characters_per_writer
        character = self.all_character[character_id]
        self._load_writer(writer_id)

        style_images, style_characters = self._style_inputs(
            writer_id, character
        )

        trajectory = self._cached_trajectories.get(character)
        if trajectory is not None:
            trajectory = trajectory.copy()
            trajectory[1:, :2] -= trajectory[:-1, :2]
            trajectory = torch.from_numpy(trajectory[1:]).float()

        return {
            "traj": trajectory,
            "char_id": torch.tensor(character_id, dtype=torch.long),
            "writer_id": torch.tensor(writer_id, dtype=torch.long),
            "style_imgs": style_images,
            "style_char": style_characters,
            "char": character,
        }

    @staticmethod
    def collate_fn(batch):
        return {
            "traj": [item["traj"] for item in batch],
            "char_id": torch.stack([item["char_id"] for item in batch]),
            "writer_id": torch.stack(
                [item["writer_id"] for item in batch]
            ),
            "style_imgs": torch.stack(
                [item["style_imgs"] for item in batch]
            ),
            "char": [item["char"] for item in batch],
            "style_char": [item["style_char"] for item in batch],
        }


class EnglishDataset(Dataset):
    def __init__(self, data_dir='/data/wjp/BRUSH', training=True, num_sample=10):
        self.training = training
        self.num_sample = num_sample

        self.traj_path = os.path.join(data_dir, 'traj')
        self.img_path = os.path.join(data_dir, 'img_cropped')

        all_files_traj = sorted([f[:-4] for f in os.listdir(self.traj_path) if f.endswith('.pkl')])
        all_files_img = sorted([f for f in os.listdir(self.img_path)])

        if training:
            self.sample_traj = all_files_traj[:168]
            self.sample_img = all_files_img[:168]
        else:
            self.sample_traj = all_files_traj[168:]
            self.sample_img = all_files_img[168:]

        self.all_traj = []
        for x in self.sample_traj:
            path = os.path.join(self.traj_path, x + '.pkl') 
            with open(path, 'rb') as f:
                data = pickle.load(f)
                for d in data:
                    label = list(d.keys())[0]
                    traj = data[label]
                    writer = int(x)
                    self.all_traj.append((label,traj,writer))

        random.shuffle(self.all_traj)

    def __getitem__(self, index):
        label, traj, writer = self.all_traj[index]
        traj[1:, :2] -= traj[:-1, :2]
        
        transform = transforms.ToTensor()  

        writer_dir = os.path.join(self.img_path, writer)
        all_imgs = [f for f in os.listdir(writer_dir) if f.endswith('.png')]
        selected = random.sample(all_imgs, self.num_sample)

        tensors = []
        for img_name in selected:
            img_path = os.path.join(writer_dir, img_name)
            img = Image.open(img_path)
            img_t = transform(img)  # [C, H, W]
            tensors.append(img_t)

        img_tensor = torch.stack(tensors, dim=0)

        _, C, H, W = img_tensor.shape
        crop_w = 128
        crop_h = 128
        left = random.randint(0, W - crop_w)
        top = 0
        cropped_tensor = img_tensor[:, :, top:top+crop_h, left:left+crop_w]  

        return {
            'traj': torch.tensor(traj[1:], dtype=torch.float),
            'char_id': label,
            'writer_id': torch.tensor(int(writer), dtype=torch.long),
            'style_imgs': torch.tensor(cropped_tensor, dtype=torch.float)
        }

    def __len__(self):
        return len(self.all_traj)

    def collate_fn_(self, batch):
        traj = [b['traj'] for b in batch]
        traj_len = torch.tensor([c.shape[0] for c in traj], dtype=torch.long)
        padded_traj = pad_sequence(traj , batch_first=True)
        for i, length in enumerate(traj_len):
            padded_traj[i, length:, -1] = 1

        label = [b['label'] for b in batch]
        writer_id = torch.stack([b['writer_id'] for b in batch])
        style_imgs = torch.stack([b['style_imgs'] for b in batch])    

        return {
            'traj': padded_traj,          
            'traj_len': traj_len,         
            'writer_id': writer_id,        
            'style_imgs': style_imgs,                    
            'char': label
        }


"""
 loading generated online characters for evaluating the generation quality
"""
class Online_Dataset(Dataset):
    def __init__(self, data_path):
        lmdb_path = os.path.join(data_path, 'test')
        print("loading characters from", lmdb_path)
        if not os.path.exists(lmdb_path):
            raise IOError("input the correct lmdb path")

        self.char_dict = pickle.load(open(os.path.join(data_path, 'character_dict.pkl'), 'rb'))
        self.lmdb_path = lmdb_path
        self.lmdb = None
        self.lmdb_pid = None
        env = _open_generated_lmdb(lmdb_path)
        with env.begin(write=False) as txn:
            self.num_sample = int(txn.get('num_sample'.encode('utf-8')).decode())
            self.indexes = list(range(0, self.num_sample))
        env.close()

    def _get_lmdb(self):
        pid = os.getpid()
        if self.lmdb is None or self.lmdb_pid != pid:
            if self.lmdb is not None:
                self.lmdb.close()
            self.lmdb = _open_generated_lmdb(self.lmdb_path)
            self.lmdb_pid = pid
        return self.lmdb

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        with self._get_lmdb().begin(write=False) as txn:
            values = [txn.get(str(index).encode('utf-8')) for index in indices]
        samples = []
        for index, value in zip(indices, values):
            if value is None:
                raise KeyError(f"Missing online LMDB sample: {index}")
            data = pickle.loads(value)
            character_id, coords, writer_id, coords_gt = data['character_id'], \
                data['coordinates'], data['writer_id'], data['coords_gt']
            try:
                coords, coords_gt = corrds2xys(coords), corrds2xys(coords_gt)
            except Exception:
                print('Error in character format conversion')
                samples.append(self[index + 1])
                continue
            samples.append({'coords': torch.Tensor(coords),
                            'character_id': torch.Tensor([character_id]),
                            'writer_id': torch.Tensor([writer_id]),
                            'coords_gt': torch.Tensor(coords_gt)})
        return samples

    def __len__(self):
        return len(self.indexes)

    def collate_fn_(self, batch_data):
        bs = len(batch_data)
        max_len = max([s['coords'].shape[0] for s in batch_data])
        max_len_gt = max([h['coords_gt'].shape[0] for h in batch_data])
        output = {'coords': torch.zeros((bs, max_len, 5)),  # preds -> (x,y,state) 
                  'coords_gt':torch.zeros((bs, max_len_gt, 5)), # gt -> (x,y,state) 
                  'coords_len': torch.zeros((bs, )),
                  'len_gt': torch.zeros((bs, )),
                  'character_id': torch.zeros((bs,)),
                  'writer_id': torch.zeros((bs,))}

        for i in range(bs):
            s = batch_data[i]['coords'].shape[0]
            output['coords'][i, :s] = batch_data[i]['coords']
            h =  batch_data[i]['coords_gt'].shape[0]
            output['coords_gt'][i, :h] = batch_data[i]['coords_gt']
            output['coords_len'][i], output['len_gt'][i] = s, h
            output['character_id'][i] = batch_data[i]['character_id']
            output['writer_id'][i] = batch_data[i]['writer_id']
        return output
    

class UserDataset(Dataset):
    def __init__(self, root='data', dataset='CHINESE', style_path='style_samples'):
        data_path = os.path.join(root, script[dataset][0])
        self.content = pickle.load(open(os.path.join(data_path, script[dataset][1]), 'rb')) #content samples
        self.char_dict = pickle.load(open(os.path.join(data_path, 'character_dict.pkl'), 'rb'))
        self.style_path = glob.glob(style_path+'/*.[jp][pn]g')

    def __len__(self):
        return len(self.char_dict)
    
    def __getitem__(self, index):
        import cv2

        char = self.char_dict[index] # content samples
        char_img = self.content[char] 
        char_img = char_img/255. # Normalize pixel values between 0.0 and 1.0
        img_list = []
        for idx in range(len(self.style_path)):
            style_img = cv2.imread(self.style_path[idx], flags=0)
            style_img = cv2.resize(style_img, (64, 64))
            style_img = style_img/255.
            img_list.append(style_img)
        img_list = np.expand_dims(np.array(img_list), 1)
        
        return {'char_img': torch.Tensor(char_img).unsqueeze(0),
                'img_list': torch.Tensor(img_list),
                'char': char}

"""
 loading generated offline characters for calculating the Style Score
 takes 15 characters belonging to the same person as one input set
"""
class test_offline_Style_Dataset(Dataset):
    def __init__(self, root=None, is_train=True, num_img=15):
        self.is_train = is_train
        self.train_path = {}
        self.test_path = {}
        self.all_len = 0
        self.num_img = num_img
        if os.path.exists(os.path.join(root, 'writer_dict.pkl')):
            self.writer_dict = pickle.load(open(os.path.join(root, 'writer_dict.pkl'), 'rb'))
        else:
            self.writer_dict = [i for i in range(60)]
        all_jpg = glob.glob(os.path.join(root,'sample/*.png'))
        all_jpg = sorted(all_jpg)
        self.all_len = len(all_jpg)
        for path in all_jpg:
            pot = os.path.basename(path).split('_')[0]
            if pot in self.test_path:
                self.test_path[pot].append(path)
            else:
                self.test_path[pot] = [path]

        if self.is_train:
            data_path = self.train_path
        else:
            data_path = self.test_path
        self.indexs = data_path
        assert len(self.indexs) > 0, "input valid dataset!"
        print("loading %d datasets" % (len(self.indexs)))
        self.num_class = len(self.writer_dict)

    def __getitem__(self, index):
        num_random = self.num_img
        img_list = []
        label_list = []
        pot_name = random.choice(list(self.indexs.keys()))
        tmp_path = self.indexs[pot_name]
        random_indexs = random.sample(tmp_path,num_random)
        for path in random_indexs:
            img = Image.open(path).convert('L')
            data = transform_data(img)
            img_list.append(data)
        label = int(pot_name)
        img_list = torch.cat(img_list,0)
        if num_random==1:
            char = os.path.basename(path).split('_')[1]
            return img_list, label, char
        return img_list, label

    def __len__(self):
        return self.all_len

"""
 loading generated online characters for calculating the Content Score
"""
class Online_Gen_Dataset(Dataset):
    def __init__(self, data_path='lmdb', is_train=True):
        self.is_train = is_train
        if is_train:
            lmdb_path = os.path.join(data_path, 'train')
        else:
            lmdb_path = os.path.join(data_path, 'test')
        if not os.path.exists(lmdb_path):
            print("input the correct lmdb path")
            raise NotImplementedError
        
        self.char_dict = pickle.load(open(os.path.join(data_path, 'character_dict.pkl'), 'rb'))
        self.lmdb_path = lmdb_path
        self.lmdb = None
        self.lmdb_pid = None
        self.max_len = -1 
        self.alphabet = '' 
        self.cat_xy_grid = True

        env = _open_generated_lmdb(lmdb_path)
        with env.begin(write=False) as txn:
            self.num_sample = int(txn.get('num_sample'.encode('utf-8')).decode())
            if len(self.alphabet) <= 0:
                self.indexes = list(range(0, self.num_sample))
            else:
                print('filter data out of alphabet')
                self.indexes = []
                for i in range(self.num_sample):
                    data_id = str(i).encode('utf-8')
                    data_byte = txn.get(data_id)
                    character_id = pickle.loads(data_byte)['character_id']
                    tag_char = self.char_dict[character_id]
                    if tag_char in self.alphabet:
                        self.indexes.append(i)
        env.close()

    def _get_lmdb(self):
        pid = os.getpid()
        if self.lmdb is None or self.lmdb_pid != pid:
            if self.lmdb is not None:
                self.lmdb.close()
            self.lmdb = _open_generated_lmdb(self.lmdb_path)
            self.lmdb_pid = pid
        return self.lmdb

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        actual_indices = [
            self.indexes[index % len(self) if self.is_train else index]
            for index in indices
        ]
        with self._get_lmdb().begin(write=False) as txn:
            values = [txn.get(str(index).encode('utf-8')) for index in actual_indices]
        samples = []
        for index, value in zip(actual_indices, values):
            if value is None:
                raise KeyError(f"Missing online LMDB sample: {index}")
            data = pickle.loads(value)
            character_id, coords, writer_id = data['character_id'], data['coordinates'], data['writer_id']
            if self.is_train and self.max_len > 0:
                l_seq = sum([len(l)//2 for l in coords])
                if l_seq > self.max_len:
                    print('skip {},{}'.format(index, self.char_dict[character_id]))
                    samples.append(self[index + 1])
                    continue
            try:
                coords = corrds2xys(coords)
            except Exception:
                print('error')
                samples.append(self[index + 1])
                continue
            if coords is None:
                samples.append(self[index + 1])
                continue
            samples.append({'coords': torch.Tensor(coords),
                            'character_id': torch.Tensor([character_id]),
                            'writer_id': torch.Tensor([writer_id])})
        return samples

    def __len__(self):
        return len(self.indexes)

    def collate_fn_(self, batch_data):
        bs = len(batch_data)
        max_len = max([s['coords'].shape[0] for s in batch_data])
        output = {'coords': torch.zeros((bs, max_len, 5)),
                  'coords_len': torch.zeros((bs, )),
                  'character_id': torch.zeros((bs,)),
                  'writer_id': torch.zeros((bs,))}
       
        for i in range(bs):
            s = batch_data[i]['coords'].shape[0]
            output['coords'][i, :s] = batch_data[i]['coords']
            output['coords_len'][i] = s
            output['character_id'][i] = batch_data[i]['character_id']
            output['writer_id'][i] = batch_data[i]['writer_id']

        return output
    

if __name__ == "__main__":
    dataset = ScriptDataset()

    data_loader = torch.utils.data.DataLoader(dataset, batch_size=64, collate_fn=dataset.collate_fn_)

    for batch in data_loader:
        print(batch['coords'].shape)
        print(batch['img_list'].shape)
        print(batch['img_label'].shape)
        print(batch['writer_id'].shape)
        print(batch['character_id'].shape)
        print(batch['char_img'].shape)
        break

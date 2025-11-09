import os
import json
import cv2
import numpy as np
from tqdm import tqdm

class CBIRSystem:
    def __init__(self, descriptors_path='descripteurs.json'):
        self.descriptors_path = descriptors_path
        self.descriptors = {}

    def _ensure_folder(self, path):
        d = os.path.dirname(path)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)

    def save_descriptors(self, path=None):
        path = path or self.descriptors_path
        self._ensure_folder(path)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.descriptors, f, indent=2)

    def load_descriptors(self, path=None):
        path = path or self.descriptors_path
        if not os.path.exists(path):
            self.descriptors = {}
            return
        with open(path, 'r', encoding='utf-8') as f:
            self.descriptors = json.load(f)
        for k, v in list(self.descriptors.items()):
            self.descriptors[k] = np.array(v, dtype=np.float32)

    def extract_descriptor(self, img_or_path, bins=16, color_space='RGB'):
        if isinstance(img_or_path, str):
            img = cv2.imread(img_or_path)
            if img is None:
                raise FileNotFoundError(f"Impossible de lire l'image: {img_or_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = img_or_path.copy()
        
        img = cv2.resize(img, (256, 256))

        if color_space.upper() == 'HSV':
            img_cs = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        elif color_space.upper() == 'LAB':
            img_cs = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        else:
            img_cs = img

        hist_list = []
        for ch in range(img_cs.shape[2]):
            hist = cv2.calcHist([img_cs], [ch], None, [bins], [0, 256]).flatten()
            if hist.sum() > 0:
                hist = hist / hist.sum()
            hist_list.append(hist)
        
        return np.concatenate(hist_list).astype(np.float32)

    def build_index(self, dataset_folder, bins=16, color_space='RGB', extensions=None, save=True):
        if extensions is None:
            extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        
        files = []
        for root, _, filenames in os.walk(dataset_folder):
            for f in filenames:
                if f.lower().endswith(extensions):
                    files.append(os.path.join(root, f))

        self.descriptors = {}
        for p in tqdm(sorted(files), desc='Indexation'):
            try:
                desc = self.extract_descriptor(p, bins=bins, color_space=color_space)
                rel_path = os.path.relpath(p, dataset_folder)
                self.descriptors[rel_path] = desc.tolist()
            except Exception as e:
                print(f'Erreur pour {p}: {e}')
        
        if save:
            self.save_descriptors()
        self.load_descriptors()

    def histogram_intersection(self, h1, h2):
        return float(np.sum(np.minimum(h1, h2)))

    def euclidean(self, h1, h2):
        return float(np.linalg.norm(h1 - h2))

    def chi2(self, h1, h2):
        eps = 1e-10
        return float(0.5 * np.sum(((h1 - h2) ** 2) / (h1 + h2 + eps)))

    def correlation(self, h1, h2):
        h1m = h1 - h1.mean()
        h2m = h2 - h2.mean()
        denom = (np.sqrt((h1m**2).sum()) * np.sqrt((h2m**2).sum()))
        return 0.0 if denom == 0 else float((h1m * h2m).sum() / denom)

    def search(self, query_path_or_img, top_k=6, distance='intersection', bins=16, color_space='RGB'):
        if not self.descriptors:
            self.load_descriptors()
            if not self.descriptors:
                raise ValueError("Aucun descripteur chargé. Veuillez d'abord indexer le dataset.")
        
        q = self.extract_descriptor(query_path_or_img, bins=bins, color_space=color_space)
        results = []
        
        for name, desc in self.descriptors.items():
            d = np.array(desc, dtype=np.float32)
            if distance == 'intersection':
                score = self.histogram_intersection(q, d)
            elif distance == 'euclidean':
                score = self.euclidean(q, d)
            elif distance == 'chi2':
                score = self.chi2(q, d)
            elif distance == 'correlation':
                score = self.correlation(q, d)
            else:
                score = self.histogram_intersection(q, d)
            
            results.append((name, score))

        reverse_sort = distance in ('intersection', 'correlation')
        results.sort(key=lambda x: x[1], reverse=reverse_sort)
        return results[:top_k]
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from typing import List, Tuple
import torch.nn.functional as F
import numpy as np
import random
from sklearn.ensemble import RandomForestClassifier

class DNASequence():
    def __init__(self, bases: str, k: int = 5):
        self.bases = bases
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if k > len(bases):
            raise ValueError("k should be smaller than the bases sequence.")
        self.k = k
        self.kmers = []

    def get_kmers(self, superposition: int = None) -> list[str]:
        """
        Generate k-mers of length `k` from a DNA sequence, with configurable overlap (superposition).

        Parameters:
        self.bases (str): A string representing the DNA sequence (e.g., "ACGTGCA").
        k (int): The length of each k-mer.
        superposition (int, optional): The number of overlapping characters between consecutive k-mers.
                                       Must be between 0 and k-1. Defaults to k-1.

        Returns:
        list[str]: A list of k-mers (substrings of length k).
        """
        if superposition is None:
            superposition = self.k - 1
        if not (0 <= superposition < self.k):
            raise ValueError("superposition must be in the range [0, k-1].")
        
        step = self.k - superposition
        self.kmers = [self.bases[i:i+self.k] for i in range(0, len(self.bases) - self.k + 1, step)]
        return self.kmers


    def get_kmer_positions(self) -> dict[str, list[int]]:
        """
        Map each k-mer to a list of positions where it occurs.
        """
        self.kmer_positions = {}
        if not self.kmers:
            self.get_kmers()
        for position, kmer in enumerate(self.kmers):
            self.kmer_positions.setdefault(kmer, []).append(position)

        return self.kmer_positions

class KmerEncoder:
    def __init__(self, mapping: dict[str, list[int]], use_neighbors: bool = True, embedding: str = "position"):
        """
        mapping: dicionário base -> vetor (ex: {'A': [1,0], ...})
        use_neighbors: se True, inclui as relações de vizinhança (X,Y)
        """
        self.encoding = mapping
        self.use_neighbors = use_neighbors
        self.embedding = embedding
        self.groups = {
            'A': 'purine',
            'G': 'purine',
            'C': 'pyrimidine',
            'T': 'pyrimidine'
        }

    def _position(self, base1: str, base2: str, direction: str) -> float:
        if base2 is None:
            return 0.0
        if base1 == base2:
            return 1.0 if direction == 'right' else -1.0
        if self.groups[base1] == self.groups[base2]:
            return 0.5 if direction == 'right' else -0.5
        return -1.0 if direction == 'right' else 1.0

    def _local(self, base1: str, base2: str) -> float:
        if base2 is None:
            return 0.0
        if base1 == base2:
            return 0.0
        if self.groups[base1] == self.groups[base2] and self.groups[base1] == 'purine':
            return 0.5
        if self.groups[base1] == self.groups[base2] and self.groups[base1] == 'pyrimidine':
            return -0.5
        if self.groups[base1] != self.groups[base2] and self.groups[base1] == 'purine':
            return 1.0
        return -1.0

    def encode_kmer(self, kmer: str) -> torch.Tensor:

        example_key = next(iter(self.encoding.keys()))
        pair_mode = len(example_key) == 2

        if pair_mode:
            vectors = []
            for i in range(0, len(kmer) - 1, 2):
                pair = kmer[i:i+2]
                vectors.append(self.encoding[pair])
            return torch.tensor(vectors, dtype=torch.float).view(-1)
        
        #
        # Without neighbors
        #
        if not self.use_neighbors:
            return torch.tensor([self.encoding[b] for b in kmer], dtype=torch.float).view(-1)

        #
        # With neighbors
        #
        lefts = [None] + list(kmer[:-1])
        centers = list(kmer)
        rights = list(kmer[1:]) + [None]

        if self.embedding == 'position':
            data = [
                [self._position(c, l, 'left')] + self.encoding[c] + [self._position(c, r, 'right')]
                for l, c, r in zip(lefts, centers, rights)
            ]
        else:
            data = [
                [self._local(c, l)] + self.encoding[c] + [self._local(c, r)]
                for l, c, r in zip(lefts, centers, rights)
            ]
        
        return torch.tensor(data, dtype=torch.float).view(-1)

class KmerDataset(Dataset):
    def __init__(self, kmers: List[int]):
        self.encoded = kmers

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, idx):
        return self.encoded[idx], idx  # Use index as label

class KmerModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)  # Logits

class KmerNN():

    def __init__(self, input_size, num_classes):
        self.input_size = input_size
        self.num_classes = num_classes
        set_seed(42)
        
    def train_model(self, train_dataset, hidden_dim=64, epochs=100, lr=0.001):
        self.input_dim = self.input_size

        self.train_dataset = train_dataset
        dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(42))

        self.model = KmerModel(self.input_dim, hidden_dim, self.num_classes)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            for x, y in dataloader:
                x = x.float()
                logits = self.model(x)
                loss = self.criterion(logits, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        return self.model

    def infer_top3(self, query_kmer: str) -> List[Tuple[str, float]]:
        self.model.eval()
        with torch.no_grad():
            
            tensor = torch.from_numpy(query_kmer).float()
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze()
            top_probs, top_indices = torch.topk(probs, k=3)
            return zip(top_indices, top_probs)

class KmerRF():

    def __init__(self, input_size, num_classes):
        self.input_size = input_size
        self.num_classes = num_classes
        set_seed(42)

    def train_model(self, train_dataset, n_estimators=100, max_depth=None):

        X = []
        y = []

        for i in range(len(train_dataset)):
            x, label = train_dataset[i]

            if isinstance(x, np.ndarray):
                X.append(x)
            else:
                X.append(x.detach().cpu().numpy())

            y.append(label)

        X = np.vstack(X)
        y = np.array(y)

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X, y)
        return self.model

    def infer_top3(self, query_kmer):

        if isinstance(query_kmer, np.ndarray):
            x = query_kmer.reshape(1, -1)
        else:
            x = query_kmer.detach().cpu().numpy().reshape(1, -1)

        probs = self.model.predict_proba(x)[0]

        top_indices = np.argsort(probs)[-3:][::-1]
        top_probs = probs[top_indices]

        return list(zip(top_indices, top_probs))

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
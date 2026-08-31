import random
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

DNA_ALPHABET = ["A", "T", "C", "G"]

# ==========================================================
# Benchmark Sample
# ==========================================================

@dataclass
class BenchmarkSample:
    scenario: str
    base_sequence: str
    query_sequence: str
    metadata: Dict

# ==========================================================
# Sequence Benchmark Generator
# ==========================================================

class SequenceBenchmark:

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    # ==========================================================
    # Utilities
    # ==========================================================

    def _random_base(self, length: int) -> str:
        return "".join(self.rng.choice(DNA_ALPHABET) for _ in range(length))

    def _mutate_base(self, base: str) -> str:
        choices = [x for x in DNA_ALPHABET if x != base]
        return self.rng.choice(choices)

    def _choose_spaced_positions(self, seq_length: int, n_positions: int, min_spacing: int) -> List[int]:

        positions = []
        attempts = 0
        max_attempts = 10000

        while len(positions) < n_positions and attempts < max_attempts:

            candidate = self.rng.randint(0, seq_length - 1)
            valid = True

            for p in positions:
                if abs(candidate - p) < min_spacing:
                    valid = False
                    break

            if valid:
                positions.append(candidate)

            attempts += 1

        positions.sort()

        if len(positions) != n_positions:
            raise ValueError("Could not generate spaced positions. "
                             "Reduce n_positions or min_spacing.")

        return positions

    def _sample_size(self, fixed_size: Optional[int], size_range: Optional[Tuple[int, int]]) -> int:

        if fixed_size is not None:
            return fixed_size

        if size_range is not None:
            return self.rng.randint(size_range[0], size_range[1])

        raise ValueError("Provide either fixed_size or size_range")

    # ==========================================================
    # 1. Mismatch Benchmark
    # ==========================================================
    def mismatch(self, base_sequence: str, n_mismatches: Optional[int] = None, 
                 mismatch_range: Optional[Tuple[int, int]] = (1, 10), min_spacing: int = 5, edge_margin: int = 3) -> BenchmarkSample:
    
        seq = list(base_sequence)
        seq_len = len(seq)
    
        # Sample number of mismatches
        n_mismatches = self._sample_size(fixed_size=n_mismatches, size_range=mismatch_range,)
    
        # Valid positions region
        valid_start = edge_margin
        valid_end = seq_len - edge_margin - 1
        valid_length = valid_end - valid_start + 1
    
        if n_mismatches > valid_length:
            raise ValueError("Too many mismatches for valid region")
    
        # Choose spaced positions
        positions = self._choose_spaced_positions(seq_length=valid_length, n_positions=n_mismatches,min_spacing=min_spacing,)
    
        # Shift positions into valid region
        positions = [p + valid_start for p in positions]
    
        # Apply mutations
        original_bases = {}
        mutated_bases = {}
    
        for pos in positions:
            original_bases[pos] = seq[pos]
            new_base = self._mutate_base(seq[pos])
            mutated_bases[pos] = new_base
            seq[pos] = new_base
    
        mutation_rate = n_mismatches / seq_len
    
        return BenchmarkSample(
            scenario="mismatch",
            base_sequence=base_sequence,
            query_sequence="".join(seq),
            metadata={
                "n_mismatches": n_mismatches,
                "positions": positions,
                "min_spacing": min_spacing,
                "mutation_rate": mutation_rate,
                "relative_positions": [
                    p / seq_len
                    for p in positions
                ],
                "original_bases": original_bases,
                "mutated_bases": mutated_bases,
            },
        )

    # ==========================================================
    # 1B. Block Mismatch Benchmark
    # ==========================================================
    
    def mismatch_block(self, base_sequence: str, n_blocks: Optional[int] = None, n_blocks_range: Tuple[int, int] = (1, 3),
                       block_size: Optional[int] = None, block_size_range: Tuple[int, int] = (2, 6), min_spacing: int = 5,
                       edge_margin: int = 3) -> BenchmarkSample:
    
        seq = list(base_sequence)
        seq_len = len(seq)
    
        # Sample number of blocks
        n_blocks = self._sample_size(fixed_size=n_blocks, size_range=n_blocks_range)
    
        # Sample block size
        block_size = self._sample_size(fixed_size=block_size, size_range=block_size_range)
    
        # Valid region
        valid_start = edge_margin
        valid_end = (seq_len - block_size - edge_margin)
    
        if valid_end <= valid_start:
            raise ValueError("Sequence too short for given block size")
    
        # Choose spaced block positions
        positions = self._choose_spaced_positions(
            seq_length=(valid_end - valid_start + 1),
            n_positions=n_blocks,
            min_spacing=(block_size + min_spacing),
        )
    
        # Shift positions into valid region
        positions = [p + valid_start for p in positions]
    
        # Apply block substitutions
        original_blocks = {}
        mutated_blocks = {}
    
        for pos in positions:
            original_block = "".join(seq[pos: pos + block_size])
    
            # Generate different block
            mutated_block = original_block
    
            while mutated_block == original_block:
                mutated_block = self._random_base(block_size)
    
            # Replace block
            seq[pos: pos + block_size] = list(mutated_block)
            original_blocks[pos] = original_block
            mutated_blocks[pos] = mutated_block
    
        total_mutated_bases = n_blocks * block_size
    
        mutation_rate = (total_mutated_bases / seq_len)
    
        return BenchmarkSample(
            scenario="mismatch_block",
            base_sequence=base_sequence,
            query_sequence="".join(seq),
            metadata={
                "n_blocks": n_blocks,
                "block_size": block_size,
                "positions": positions,
                "min_spacing": min_spacing,
                "mutation_rate": mutation_rate,
                "total_mutated_bases": (
                    total_mutated_bases
                ),
                "relative_positions": [
                    p / seq_len
                    for p in positions
                ],
                "original_blocks": original_blocks,
                "mutated_blocks": mutated_blocks,
            },
        )
    
    # ==========================================================
    # 2. Insertion Benchmark
    # ==========================================================

    def insertion(self, base_sequence: str, insertion_size: Optional[int] = None, insertion_size_range: Optional[Tuple[int, int]] = (1, 10),
                  insertion_position: int = None, random_position: bool = True, edge_margin: int = 5) -> BenchmarkSample:

        seq_len = len(base_sequence)

        # Sample insertion size
        insertion_size = self._sample_size(fixed_size=insertion_size, size_range=insertion_size_range)

        # Random insertion position
        if insertion_position is None:
            if random_position:

                min_pos = edge_margin
                max_pos = seq_len - edge_margin
                insertion_position = self.rng.randint(min_pos, max_pos)

            else:
                insertion_position = seq_len // 2

        insertion_seq = self._random_base(insertion_size)

        query = (base_sequence[:insertion_position] + insertion_seq + base_sequence[insertion_position:])

        return BenchmarkSample(
            scenario="insertion",
            base_sequence=base_sequence,
            query_sequence=query,
            metadata={
                "insertion_size": insertion_size,
                "insertion_position": insertion_position,
                "inserted_sequence": insertion_seq,
                "relative_position": (
                    insertion_position / seq_len
                ),
            },
        )

    # ==========================================================
    # 3. Deletion Benchmark
    # ==========================================================

    def deletion(self, base_sequence: str, deletion_size: Optional[int] = None, deletion_size_range: Optional[Tuple[int, int]] = (1, 10),
                 deletion_position: int = None, random_position: bool = True, edge_margin: int = 5) -> BenchmarkSample:

        seq_len = len(base_sequence)
        # Sample deletion size
        deletion_size = self._sample_size(fixed_size=deletion_size, size_range=deletion_size_range)

        # Random deletion position
        if deletion_position is None:
            if random_position:
                min_pos = edge_margin
                max_pos = (seq_len - deletion_size - edge_margin)
                deletion_position = self.rng.randint(min_pos, max_pos)

            else:
                deletion_position = seq_len // 2

        deleted_fragment = base_sequence[deletion_position:deletion_position + deletion_size]
        query = (base_sequence[:deletion_position] + base_sequence[deletion_position + deletion_size:])

        return BenchmarkSample(
            scenario="deletion",
            base_sequence=base_sequence,
            query_sequence=query,
            metadata={
                "deletion_size": deletion_size,
                "deletion_position": deletion_position,
                "deleted_fragment": deleted_fragment,
                "relative_position": (
                    deletion_position / seq_len
                ),
            },
        )

    # ==========================================================
    # 4. Overhang Benchmark
    # ==========================================================

    def overhang(self, base_sequence: str, prefix_size: Optional[int] = None, suffix_size: Optional[int] = None,
                 prefix_size_range: Tuple[int, int] = (5, 20), suffix_size_range: Tuple[int, int] = (5, 20)) -> BenchmarkSample:

        prefix_size = self._sample_size(fixed_size=prefix_size, size_range=prefix_size_range)
        suffix_size = self._sample_size(fixed_size=suffix_size, size_range=suffix_size_range)

        prefix = self._random_base(prefix_size)
        suffix = self._random_base(suffix_size)
        query = prefix + base_sequence + suffix

        return BenchmarkSample(
            scenario="overhang",
            base_sequence=base_sequence,
            query_sequence=query,
            metadata={
                "prefix_size": prefix_size,
                "suffix_size": suffix_size,
                "prefix": prefix,
                "suffix": suffix,
            },
        )

    # ==========================================================
    # 5. Shift Benchmark
    # ==========================================================

    def shift(self, base_sequence: str, shift_size: Optional[int] = None, shift_size_range: Tuple[int, int] = (1, 10),
              direction: str = "right", pad_random: bool = True) -> BenchmarkSample:

        seq_len = len(base_sequence)
        shift_size = self._sample_size(fixed_size=shift_size, size_range=shift_size_range)

        if shift_size >= seq_len:
            raise ValueError("shift_size must be smaller than sequence length")

        if direction not in ["left", "right"]:
            raise ValueError("direction must be 'left' or 'right'")

        if direction == "right":
            padding = (self._random_base(shift_size) if pad_random else "-" * shift_size)
            query = (padding + base_sequence[:-shift_size])

        else:
            padding = (self._random_base(shift_size) if pad_random else "-" * shift_size)
            query = (base_sequence[shift_size:] + padding)

        return BenchmarkSample(
            scenario="shift",
            base_sequence=base_sequence,
            query_sequence=query,
            metadata={
                "shift_size": shift_size,
                "direction": direction,
                "pad_random": pad_random,
                "relative_shift": (
                    shift_size / seq_len
                ),
            },
        )

    # ==========================================================
    # Batch dataset generation
    # ==========================================================

    def generate_dataset(self, generator: str, base_sequence: str, n_samples: int = 100, **kwargs) -> List[BenchmarkSample]:

        if not hasattr(self, generator):
            raise ValueError(f"Unknown generator: {generator}")

        method = getattr(self, generator)

        return [
            method(
                base_sequence=base_sequence,
                **kwargs
            )
            for _ in range(n_samples)
        ]
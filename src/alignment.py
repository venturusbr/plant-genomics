import numpy as np
from enum import Enum
from kmer import DNASequence, KmerNN
from qrc import Embeddings
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple
from Bio.Align import PairwiseAligner as PA

class MatchData():
    def __init__(self, bases: str, pos: int, score: float):
        self.bases = bases
        self.pos = pos
        self.score = score

class FoundKmer():
    def __init__(self, bases: str, original_pos: int):
        self.bases = bases
        self.original_pos = original_pos
        self.matches = []

    def add_match(self, match_bases: str, match_pos: int, match_score: float):
        match = MatchData(bases=match_bases, pos=match_pos, score=match_score)
        self.matches.append(match)

    def print(self):
        print(f"{self.bases}: {self.original_pos}")
        for match in self.matches:
            print(f"\t{match.bases}: {match.pos}\t{match.score}")

class Eval():
    def __init__(self, seq1: str, seq2: str):
        assert len(seq1) == len(seq2), "The sequences should have the same length."
        self.sequence1 = seq1
        self.sequence2 = seq2

    def identity_score(self) -> float:
        """
        Calculates the proportion of identical positions between two aligned sequences.
        Useful for measuring how similar the sequences are after alignment.
        
        Returns:
            A value between 0 and 1 representing the fraction of identical characters.
        """
        matches = sum(a == b for a, b in zip(self.sequence1, self.sequence2))
        return matches / len(self.sequence1)

    def similarity_score(self) -> float:
        """
        Calculates a similarity score considering matches and transitions (A-G, C-T).
        This can be useful for DNA, where certain substitutions are more biologically probable.
        
        Returns:
            A value between 0 and 1 representing the average similarity.
        """
        transitions = {('A', 'G'), ('G', 'A'), ('C', 'T'), ('T', 'C')}
        matches = 0
        for a, b in zip(self.sequence1, self.sequence2):
            if a == b:
                matches += 1
            elif (a, b) in transitions:
                matches += 0.5
        return matches / len(self.sequence1)

    def alignment_score(self, match=1, mismatch=-1, gap=-2) -> int:
        """
        Calculates a simple alignment score based on a scoring scheme.
        It is useful for comparing methods under the same scoring criteria.
        
        Args:
            match: Score for matches (default +1).
            mismatch: Penalty for mismatches (default -1).
            gap: Penalty for gaps (default -2).
        
        Returns:
            Total alignment score.
        """
        score = 0
        for a, b in zip(self.sequence1, self.sequence2):
            if a == '-' or b == '-':
                score += gap
            elif a == b:
                score += match
            else:
                score += mismatch
        return score

    def alignment_score_affine(self, match: int = 1, mismatch: int = -1, gap_open: int = -2, gap_extend: int = -1) -> int:
        """
        Calculates the alignment score using an affine penalty for gaps.
        Differentiates between gap opening and gap extension, as in realistic biological models.
        
        Args:
            match: Score for matches (default +1).
            mismatch: Penalty for mismatches (default -1).
            gap_open: Gap opening penalty (default -2).
            gap_extend: Gap extension penalty (default -1).
        
        Returns:
            Total alignment score.
        """
        score = 0
        in_gap1 = False
        in_gap2 = False
    
        for a, b in zip(self.sequence1, self.sequence2):
            # Caso 1: gap na seq1
            if a == '-' and b != '-':
                if not in_gap1:
                    score += gap_open
                    in_gap1 = True
                else:
                    score += gap_extend
                in_gap2 = False
            elif b == '-' and a != '-':
                if not in_gap2:
                    score += gap_open
                    in_gap2 = True
                else:
                    score += gap_extend
                in_gap1 = False
            else:
                in_gap1 = in_gap2 = False
                if a == b:
                    score += match
                else:
                    score += mismatch
    
        return score

class PairwiseAligner():
    def __init__(self, base_genome: str , kmer_nn: KmerNN, embedding_search_kmer:Embeddings, search_kmer: List[str], k: int = 5, verbose: bool = False, parallel: bool = True):

        """
        Pairwise alignment between the base genome and search k-mers using learned embeddings.

        Args:
            base_genome: Reference genome sequence.
            kmer_nn: Trained neural network for k-mer similarity.
            embedding_search_kmer: Embeddings for search k-mers.
            search_kmer: List of k-mer sequences to align.
            k: K-mer size.
            verbose: Whether to print alignment details.
            parallel: Whether to parallelize correlation building.
        """
        
        self.k = k
        self.verbose = verbose
        self.parallel = parallel

        # Base genome preprocessing
        self.base_genome = base_genome
        base_sequence = DNASequence(bases=self.base_genome, k=self.k)
        self.base_kmer = base_sequence.get_kmers()
        self.kmer_dict = base_sequence.get_kmer_positions()
        self.unique_kmers = list(self.kmer_dict.keys())
        self.kmer_positions = {k: np.array(v) for k, v in self.kmer_dict.items()}

        # Models and search data
        self.kmer_nn = kmer_nn
        self.embedding_search_kmer = embedding_search_kmer
        self.search_kmer = search_kmer

    class PaddingPos(Enum):
        LEFT = 1
        RIGHT = 2

    def best_position(self, found_kmer: str, original_pos: int) -> int:
        """Finds the closest position of a k-mer in the base genome."""
        positions = self.kmer_positions[found_kmer]
        return int(positions[np.argmin(np.abs(positions - original_pos))])

    def _process_single_kmer(self, i_skmer: Tuple[int, np.ndarray]) -> FoundKmer:
        """Helper for parallel correlation building."""
        i, skmer = i_skmer
        top3 = self.kmer_nn.infer_top3(query_kmer=np.array([skmer]))
        found_kmer = FoundKmer(self.search_kmer[i], i)
        for kmer_idx, prob in top3:
            base_kmer = self.unique_kmers[kmer_idx]
            found_kmer.add_match(base_kmer, self.best_position(base_kmer, i), prob)
        return found_kmer
    
    def build_kmers_correlations(self):
        """Builds correlations between query k-mers and base genome k-mers."""
        iterator = enumerate(self.embedding_search_kmer)

        if self.parallel:
            with ThreadPoolExecutor() as executor:
                found_kmers = list(executor.map(self._process_single_kmer, iterator))
        else:
            found_kmers = [self._process_single_kmer(x) for x in iterator]

        self.sorted_kmer_correlations = sorted(found_kmers, key=lambda x: x.original_pos)

        if self.verbose:
            for fk in self.sorted_kmer_correlations:
                fk.print()
    
    def colpase_buffer(self, bases: str, padding_pos: "PairwiseAligner.PaddingPos") -> str:
        """Adds padding ('-') to the left or right of the given bases."""
        padding = "-" * len(bases)
        return bases + padding if padding_pos == self.PaddingPos.RIGHT else padding + bases
    
    def align_kmer(self, base_kmer: str, search_kmer: str) -> Tuple[str, str]:
        """Performs pairwise character-level alignment between two k-mers."""
        base_result, search_result = [], []
        base_buffer, search_buffer = [], []

        for b, s in zip(base_kmer, search_kmer):
            if b == s:
                if base_buffer:
                    base_result.append(self.colpase_buffer("".join(base_buffer), self.PaddingPos.RIGHT))
                    search_result.append(self.colpase_buffer("".join(search_buffer), self.PaddingPos.LEFT))
                    base_buffer.clear()
                    search_buffer.clear()
                base_result.append(b)
                search_result.append(s)
            else:
                base_buffer.append(b)
                search_buffer.append(s)

        if base_buffer:
            base_result.append(self.colpase_buffer("".join(base_buffer), self.PaddingPos.RIGHT))
            search_result.append(self.colpase_buffer("".join(search_buffer), self.PaddingPos.LEFT))

        return "".join(base_result), "".join(search_result)

    def align_kmer_NW(self, base_kmer: str, search_kmer: str) -> Tuple[str, str]:
        
        aligner = PA()
        aligner.mode = "global"

        alignments = aligner.align(base_kmer, search_kmer)[0]

        def extract(line):
            return [p for p in line.split() if any(c.isalpha() or c == '-' for c in p)][0]

        aligned_base = extract(alignments[0])
        aligned_search = extract(alignments[1])

        return aligned_base, aligned_search
    
    def _flush_buffers(self, base_buffer: List[str], search_buffer: List[str], base_result: List[str], search_result: List[str]):
        """Flushes buffers into result lists."""
        if base_buffer:
            base_result.append(self.colpase_buffer("".join(base_buffer), self.PaddingPos.RIGHT))
            search_result.append(self.colpase_buffer("".join(search_buffer), self.PaddingPos.LEFT))
            base_buffer.clear()
            search_buffer.clear()
    
    def align(self, mismatch = 2, kmer = 8, threshold = 0.48):

        """
        Build alignments between `base_genome` and `search_kmer` using k-mer correlations.
    
        High-level workflow:
        1. Scan sorted k-mer correlations and group contiguous k-mer matches into segments.
        2. Filter and resolve overlapping segments.
        3. Perform Needleman–Wunsch alignments on each selected segment.
        4. Stitch aligned segments together with gap-aligned regions in between.
    
        Returns:
            aligned_base_str, aligned_target_str
        """

        # Local bindings for speed and readability
        correlations = self.sorted_kmer_correlations
        search_kmer = self.search_kmer
        base_kmer = self.base_kmer
        base_genome = self.base_genome
        align_NW = self.align_kmer_NW

        # Reconstruct the full target genome sequence from overlapping k-mers
        # (each k-mer contributes only its last character except the first)
        target_genome = search_kmer[0] + ''.join(t[-1] for t in search_kmer[1:])

        n = len(correlations)

        # Build contiguous k-mer subsequences
        # Each element: [target_start, base_start, length_in_kmers]
        seq_list = []
        
        started = False   # flag indicating whether we are currently inside a subsequence
        length = 0        # length of current subsequence (number of contiguous k-mers)
        begin_target = 0  # starting index in search_kmer for the current subsequence
        begin_base = 0    # starting index in base_kmer for the current subsequence
        

        # Precompute all base positions for each k-mer match
        # Used to detect whether a subsequence can continue
        pos_sets = [
                    {m.pos for m in fk.matches} if fk.matches else set()
                    for fk in correlations
        ]

        # Scan correlations to detect contiguous k-mer chains
        for i, found_kmer in enumerate(correlations):

            # Best match (highest score) for this k-mer
            match = found_kmer.matches[0]

            # Base positions matched at this index
            matches_pos = pos_sets[i]

            # Lookahead window for mismatches
            next_pos_sets = []
            for j in range(1, mismatch):
                if i + j >= n:
                    break
                nm = correlations[i + j].matches
                if nm:
                    next_pos_sets = pos_sets[i+1:i+mismatch]

            # Expected next base position if the subsequence continues
            target_pos = begin_base + length

            # Check if subsequence continues directly or via allowed mismatches
            continues = (
                target_pos in matches_pos or
                any(
                    target_pos + off + 1 in pos_set
                    for off, pos_set in enumerate(next_pos_sets)
                )
            )
            
            # Strong match: candidate for extending or starting a subsequence
            if match.score > threshold:
                
                # If we have already started a subsequence and this match continues it in the base coordinate
                # Extend current subsequence
                if started and continues:
                    length += 1
                else:
                    # Close previous subsequence if it existed
                    if (started):
                        seq_list.append([begin_target, begin_base, length])
                    else:
                        started = True

                    # Start a new subsequence
                    begin_target = found_kmer.original_pos
                    begin_base = match.pos
                    length = 1

            # Weak match: may still continue if allowed by mismatch tolerance
            elif (started):
                if continues:
                    length += 1
                else:
                    seq_list.append([begin_target, begin_base, length])
                    length = 0
                    started = False

        # If loop finished while inside a subsequence, save the last one
        if (started):
            seq_list.append([begin_target, begin_base, length])

        # Remove trivial segments (length == 1)
        # Sort seq_list by descending length, tie-breaker: smaller distance between target and base positions
        # (prefer longer matches; if equal length, prefer those where |target-base| is smaller)
        seq_list = [s for s in seq_list if s[2] > 1]
        seq_list.sort(key=lambda x: (-x[2], abs(x[0] - x[1])))
        #print(seq_list)

        # Resolve overlaps between candidate segments
        for i in range(len(seq_list)):
            for j in range(i+1, len(seq_list)):

                if seq_list[j][2] <= 1:
                    continue

                # Resolve overlaps in both target and base coordinates
                seq_list[i], seq_list[j] = self.resolve_overlaps(seq_list[i], seq_list[j], kmer, 0)
                seq_list[i], seq_list[j] = self.resolve_overlaps(seq_list[i], seq_list[j], kmer, 1)

        seq_list = [s for s in seq_list if s[2] > 1]
        #print(seq_list)

        align_length = 0
        for i in range(len(seq_list)):
            align_length += seq_list[i][2]

        # Build alignments for each selected segment
        alignments = []
        used_pairs = []

        # Prevent crossing alignments (inconsistent ordering)
        def crosses(bs, tg):
            return any((bs - a) * (tg - b) < 0 for a, b in used_pairs)

        for tg, bs, s in seq_list:

            if crosses(bs, tg):
                continue

            used_pairs.append((bs, tg))

            # Compute genomic intervals
            start_b = bs
            end_b   = bs + s + kmer - 1
            start_t = tg
            end_t   = tg + s + kmer - 1

            base   = base_genome[start_b:end_b]
            target = target_genome[start_t:end_t]

            # Local Needleman–Wunsch alignment
            alignments.append((base, target, start_b, start_t))

        alignments.sort(key=lambda x: x[2])
        #print(alignments)

        # Prepare containers to build the final stitched alignment
        # Stitch all aligned blocks into a full alignment
        final_base = []
        final_target = []
        base_pos = 0
        target_pos = 0

        total_NW = 0
        # Iterate over each aligned block and stitch with the gaps between blocks
        for ab, at, b_start, t_start in alignments:
            
            # Unaligned regions before this block
            aux_base = base_genome[base_pos:b_start]
            aux_target = target_genome[target_pos:t_start]

            # If both gaps are non-empty, align them and append
            if (aux_base) and (aux_target):
                aux_aligned_base, aux_aligned_search = align_NW(aux_base, aux_target)
                total_NW += len(aux_target)
                final_base.append(aux_aligned_base)
                final_target.append(aux_aligned_search)
            # If only base gap is present, pad target with gaps
            elif (aux_base):
                final_base.append(aux_base)
                final_target.append('-'*len(aux_base))
            # If only target gap is present, pad base with gaps
            elif (aux_target):
                final_base.append('-'*len(aux_target))
                final_target.append(aux_target)

            # Append the already-aligned block (from alignment list)
            final_base.append(base_genome[b_start:b_start+len(ab)])
            final_target.append(target_genome[t_start:t_start+len(at)])
            
            # Move positions forward past the appended block
            base_pos = b_start + len(ab)
            target_pos = t_start + len(at)

        # Handle the tail after the last aligned block
        tail_base = base_genome[base_pos:]
        tail_target = target_genome[target_pos:]
        
        if (tail_base) and (tail_target):
            aux_aligned_base, aux_aligned_search = align_NW(tail_base, tail_target)
            total_NW += len(tail_target)
            final_base.append(aux_aligned_base)
            final_target.append(aux_aligned_search)
        elif (tail_base):
                final_base.append(tail_base)
                final_target.append('-'*(len(tail_base)))
        elif (tail_target):
                final_base.append('-'*(len(tail_target)))
                final_target.append(tail_target)

        # Debug prints to inspect intermediate results
        #print(final_base)
        #print(final_target)
        print("Lenght NW: " + str(total_NW))
        # Print and return the fully-stitched alignment strings
        #print(''.join(t for t in final_base))
        #print(''.join(t for t in final_target))
        
        return ''.join(t for t in final_base), ''.join(t for t in final_target), total_NW, align_length

    def resolve_overlaps(self, list_i, list_j, size = 8, flag = 0):

        """
        Resolve overlaps between two alignment segments.
    
        list_i, list_j: [target_start, base_start, length]
        size: k-mer size
        flag:
            0 - resolve overlap in target coordinate
            1 - resolve overlap in base coordinate
        """

        # Identify which segment starts later in the chosen coordinate
        if (list_i[flag] > list_j[flag]):
            higher, lower = list_i, list_j
            precedence = "higher"
        else:
            higher, lower = list_j, list_i
            precedence = "lower"
                
        # Compute overlap length in the chosen coordinate
        overlap = (lower[flag] + lower[2] + size - 1) - higher[flag]
        if(overlap > 0):
            # Prefer keeping the longer segment
            if ((higher[2] < lower[2]) or (((higher[2] == lower[2])) and precedence == "lower")):
                # Trim the beginning of the higher segment
                higher[0] += overlap
                higher[1] += overlap
                higher[2] -= overlap
            else:
                lower[2] -= overlap
        return (lower, higher) if (precedence=="lower") else (higher, lower)
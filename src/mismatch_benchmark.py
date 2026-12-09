import numpy as np
import pickle

from alignment import PairwiseAligner, Eval
from kmer import DNASequence, KmerEncoder, KmerNN, KmerDataset
from qrc_ import Embeddings
from bloqade.analog.ir.location import Chain

def VNT_alignment(skmer, embedding_search_kmer, size_kmer, base_gen, kmer_model_param, mismatch, threshold):
    
    pairwise_aligner = PairwiseAligner(k = size_kmer, base_genome = base_gen, kmer_nn = kmer_model_param,
                                       embedding_search_kmer = embedding_search_kmer, search_kmer = skmer)
    pairwise_aligner.build_kmers_correlations()
    pairwise = pairwise_aligner.align7(mismatch = mismatch, threshold = threshold, kmer=size_kmer)

    evaluation = Eval(pairwise[0], pairwise[1])
    return evaluation, pairwise[2], pairwise[3]

def evaluation(dataset, size_kmer, QRC_parameters, base_seq, kmer_qrc, encoder, coding="local", assing="statevector"):
    evaluations_list = []

    avg_nw = 0
    avg_len = 0
    for i in range(len(dataset)):
    
        print("Target Sequence: " + str(i))
        tg = dataset[i].query_sequence
        
        search_sequence = DNASequence(bases=tg, k=size_kmer)
        skmer = search_sequence.get_kmers()
    
        encode_skmers = [encoder.encode_kmer(k) for k in skmer]
        encode_skmers = [t.tolist() for t in encode_skmers]
    
        prefix = "target_" + str(i)
        embedding_skmers = Embeddings.run_recovery(43, QRC_parameters_loc, prefix=prefix, output_dir="finalresult", pull=False)
        
        eval_qrc, nw, length  = VNT_alignment(skmer, embedding_skmers, size_kmer, base_seq, kmer_qrc, mismatch = 4, threshold = 0.48)
        evaluations_list.append(eval_qrc)

        avg_nw += nw/len(dataset[i].query_sequence)
        avg_len += length/len(dataset[i].query_sequence)

    return evaluations_list, avg_nw/len(dataset), avg_len/len(dataset)

def score(evaluation, filename=None):
    
    identity_scores = [e.identity_score() for e in evaluation]
    identity_mean = np.mean(identity_scores)
    identity_std_sample = np.std(identity_scores, ddof=1)
    
    similarity_scores = [e.similarity_score() for e in evaluation]
    similarity_mean = np.mean(similarity_scores)
    similarity_std_sample = np.std(similarity_scores, ddof=1)
    
    alignment_scores = [e.alignment_score(match=1, mismatch=-1, gap=0) for e in evaluation]
    alignment_mean = np.mean(alignment_scores)
    alignment_std_sample = np.std(alignment_scores, ddof=1)  # amostral
    
    affine_scores = [e.alignment_score_affine(match = 1, mismatch = -2, gap_open = -1, gap_extend = 0) for e in evaluation]
    affine_mean = np.mean(affine_scores)
    affine_std_sample = np.std(affine_scores, ddof=1)  # amostral
    
    # Texto formatado
    output = (
        f"Identity mean: {identity_mean}\n"
        f"Identity std: {identity_std_sample}\n"
        f"Similarity mean: {similarity_mean}\n"
        f"Similarity std: {similarity_std_sample}\n"
        f"Alignment mean: {alignment_mean}\n"
        f"Alignment std: {alignment_std_sample}\n"
        f"Affine mean: {affine_mean}\n"
        f"Affine std: {affine_std_sample}\n"
    )
    
    print(output)
    
    if filename:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"Score saved '{filename}'")

encoding_loc = {
        'A': [0.8],
        'G': [0.6],
        'C': [0.4],
        'T': [0.2]
}

bits_per_base_loc = len(list(encoding_loc.values())[0])
size_kmer_loc = 8
atoms_per_kmer_loc = bits_per_base_loc*size_kmer_loc

QRC_parameters_loc={
    "atom_number":atoms_per_kmer_loc, #number of atoms, equal to the dimension of PCA feature vector
    "geometry_spec":Chain(atoms_per_kmer_loc, lattice_spacing=10), #atom geometry - we will use a linear chain with 10 micron distance between atoms
    "encoding_scale":9.0, #scaling factor for local detuning encoding
    "rabi_frequency":6.283,#value of Rabi frequency used
    "total_time":3, #total maximum evolution time - 4 microseconds
    "time_steps":6, #number of probe times for quantum embedding collection - 8 in the 4 microsecond window
    "readouts":"ZZ", #includes both ZZ correlators together with the default Rydberg density as generated embeddings
    "lambda": 2.0, # position encoding scale
    "d0": 10.0 # base atom spacing in μm
}

if __name__ == '__main__':
    encoder_loc = KmerEncoder(encoding_loc, use_neighbors=False)
    base_sequence = "AACAAACGCACAAATTCTCAAGCTCTCAAACTCTCAAGCAAACTTCTTGC"

    base_sequence_loc = DNASequence(bases=base_sequence, k=size_kmer_loc)
    bkmers_loc = base_sequence_loc.get_kmers()
    bkmers_dict_loc = base_sequence_loc.get_kmer_positions()
    unique_kmers_list_loc = list(bkmers_dict_loc.keys())

    encode_bkmers_loc = [encoder_loc.encode_kmer(k) for k in unique_kmers_list_loc]
    encode_bkmers_loc = [t.tolist() for t in encode_bkmers_loc]

    embedding_bkmers_loc_qrc = Embeddings.run_recovery(42, QRC_parameters_loc, prefix="base", output_dir="finalresult",pull=False)
    embedding_size_loc_qrc = len(embedding_bkmers_loc_qrc[0])
    embedding_bkmers_dataset_loc_qrc = KmerDataset(embedding_bkmers_loc_qrc)

    kmer_nn_loc_qrc = KmerNN(input_size=embedding_size_loc_qrc, num_classes=len(unique_kmers_list_loc))
    kmer_nn_loc_qrc.train_model(train_dataset=embedding_bkmers_dataset_loc_qrc)

    with open("mismatch_block.pkl", "rb") as f:
        mismatch_block_ds = pickle.load(f)

    evaluations_loc_nn_qrc_mismatch, nw, length = evaluation(mismatch_block_ds[:20], size_kmer_loc, QRC_parameters_loc, base_sequence, kmer_nn_loc_qrc, encoder_loc, assing="quera")
    score(evaluations_loc_nn_qrc_mismatch, filename="score.txt")
    print(nw, length)
from kmer import DNASequence, KmerEncoder
from qrc_ import Embeddings
from bloqade.analog.ir.location import Chain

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
    
    embedding_bkmers_loc_qrc = Embeddings.run_submission_parallel(encode_bkmers_loc, QRC_parameters_loc, nshots=40, encoding="local", assing="quera", prefix="base", output_dir="results")
    print(embedding_bkmers_loc_qrc)
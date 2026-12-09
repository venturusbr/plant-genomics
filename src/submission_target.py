from kmer import DNASequence, KmerEncoder
from qrc_ import Embeddings
import pickle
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

    with open("mismatch_block.pkl", "rb") as f:
        mismatch_block_ds = pickle.load(f)

    for i in range(len(mismatch_block_ds[:20])):
    
        print("Target Sequence: " + str(i))
        tg = mismatch_block_ds[i].query_sequence
        
        search_sequence = DNASequence(bases=tg, k=size_kmer_loc)
        skmer = search_sequence.get_kmers()
    
        encode_skmers = [encoder_loc.encode_kmer(k) for k in skmer]
        encode_skmers = [t.tolist() for t in encode_skmers]
        
        prefix = "target_" + str(i)
        embedding_skmers = Embeddings.run_submission_parallel(encode_skmers, QRC_parameters_loc, nshots=40, encoding="local", assing="quera", prefix=prefix, output_dir="results2")
        print(embedding_skmers)
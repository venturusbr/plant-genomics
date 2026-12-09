import os
from sys import prefix

import numpy as np
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor

from bloqade.analog.ir.location import start
from bloqade.analog.task.exclusive import ExclusiveRemoteTask
import bloqade.analog

class Task():
    def build_task(QRC_parameters, xs1, encoding, assing):
        natoms=QRC_parameters["atom_number"]
        encoding_scale=QRC_parameters["encoding_scale"]
        dt=QRC_parameters["total_time"]/QRC_parameters["time_steps"]
    
        if encoding == "position":
            lbd = QRC_parameters["lambda"]
            d0 = QRC_parameters["d0"]
            positions = [(i * d0 + lbd * xs1[i], 0.0) for i in range(natoms)]
            
            # Create the geometry with the encoded positions
            geometry = start.add_position(positions)
        
            #builds global Rabi and detuning pulses
            rabi_oscillations_program = (geometry
                    .rydberg.rabi.amplitude.uniform.constant( #Applies a global Rabi drive
                        duration="run_time", value=QRC_parameters["rabi_frequency"]
                    )
                    .detuning.uniform.constant(duration="run_time", value=encoding_scale/2) # Applies a global detuning
                    .scale([1.0] * natoms).constant(duration="run_time", value=-encoding_scale) 
                    ) 
        elif encoding == "local":
    
            #builds global Rabi and detuning pulses
            rabi_oscillations_program = (QRC_parameters["geometry_spec"]
                    .rydberg.rabi.amplitude.uniform.constant( #Applies a global Rabi drive
                        duration="run_time", value=QRC_parameters["rabi_frequency"]
                    )
                    .detuning.uniform.constant(duration="run_time", value=encoding_scale/2) # Applies a global detuning
                    #adds local detuning according to the feature vector
                    .scale(list(xs1)).constant(duration="run_time", value=-encoding_scale)
                    )
        else:
            raise ValueError("You must provide a valid encoding: position or location")

        if(assing == "probabilistic"):
        # creates a batch of quantum programs, each assigned to a different time slice (dt, 2dt, ..., T)
            rabi_oscillation_job = rabi_oscillations_program.batch_assign(run_time=np.arange(1, QRC_parameters["time_steps"]+1, 1)*dt)
        else:
            rabi_oscillation_job = rabi_oscillations_program.assign(run_time=QRC_parameters["total_time"])
        #`batch_assign` is used to probe the quantum reservoir at a set number of timesteps.
        return rabi_oscillation_job
    
    def process_results(QRC_parameters, report):  
        embedding=[]
        natoms=QRC_parameters["atom_number"]
        try:
            for t in range(QRC_parameters["time_steps"]):
                
                # -1.0 + 2 * bitstring converts bit values from {0,1} to {−1, +1},
                # which corresponds to Z-basis eigenvalues (|0⟩ = +1, |1⟩ = -1).
                ar1=-1.0+2*((report.bitstrings())[t])
    
                # nsh1 is the number of measurement samples (shots) taken at that time step.
                nsh1=ar1.shape[0]
                
                for i in range(natoms):
                    # For each qubit i, compute the average ⟨Z⟩ over all measurement shots.
                    embedding.append(np.sum(ar1[:,i])/nsh1) #Z expectation values
                    #print(np.sum(ar1[:,i])/nsh1)
                    
                if QRC_parameters["readouts"]=="ZZ":
                    for i in range(natoms):
                        for j in range(i+1,natoms):
                            # For every distinct qubit pair (i, j), compute the ZZ correlation ⟨Z_i Z_j⟩.
                            embedding.append(np.sum(ar1[:,i]*ar1[:,j])/nsh1) #ZZ expectation values
    
        except: #In case no experimental results were obtained.
            print("No results exist.")
    
            # If something fails, fill the embedding with zeros to keep the dimensionality consistent.
            for t in range(QRC_parameters["time_steps"]):
                for i in range(natoms):
                    embedding.append(0.0)
                if QRC_parameters["readouts"]=="ZZ":
                    for i in range(natoms):
                        for j in range(i+1,natoms):
                            embedding.append(0.0)
        return embedding

    def process_statevectors(QRC_parameters, states):
        embedding = []
        natoms = QRC_parameters["atom_number"]

        for state in states:
            probs = np.abs(state.data)**2
            
            # Z
            for i in range(natoms):
                expZ = 0.0
                for basis_state, p in enumerate(probs):
                    bit = (basis_state >> i) & 1
                    expZ += p * (1.0 - 2.0*bit)
                embedding.append(expZ)
                #print(expZ)
                
            # ZZ
            if QRC_parameters["readouts"] == "ZZ":    
                for i in range(natoms):
                    for j in range(i+1, natoms):
                        expZZ = 0.0
                        for basis_state, p in enumerate(probs):
                            bi = (basis_state >> i) & 1
                            bj = (basis_state >> j) & 1
                            zi = 1.0 - 2.0*bi
                            zj = 1.0 - 2.0*bj
                            expZZ += p*zi*zj
                        embedding.append(expZZ)
        return embedding

class Embeddings():
    def get_embeddings_emulation(xs, num_examples, QRC_parameters, nshots=1000, encoding='position', parallel=False, workers=8, rt=1e-8, at=1e-8):
        if parallel:
            return np.array([Task.process_results(QRC_parameters, 
                Task.build_task(QRC_parameters, xs[data], encoding).bloqade.python().run(shots=nshots, rtol=rt, atol=at, multiprocessing=parallel, num_workers=workers, ).report())
                for data in range(num_examples)])
        else:
            return np.array([Task.process_results(QRC_parameters, 
                Task.build_task(QRC_parameters, xs[data], encoding).bloqade.python().run(shots=nshots, rtol=rt, atol=at).report())
                for data in range(num_examples)])

    @staticmethod
    def run_single(index, xs, QRC_parameters, encoding, nshots, assing, rt=1e-8, at=1e-8):
        #job = Task.build_task(QRC_parameters, xs[index, :], encoding)
        job = Task.build_task(QRC_parameters, xs[index], encoding, assing)
        if(assing == "probabilistic"):
            report = job.bloqade.python().run(shots=nshots, rtol=rt, atol=at).report()
            return Task.process_results(QRC_parameters, report)
        else:
            emu = job.bloqade.python().hamiltonian()[0]
            dt=QRC_parameters["total_time"]/QRC_parameters["time_steps"]
            times = np.arange(dt, QRC_parameters["total_time"]+1e-12,dt)
            states = list(emu.evolve(times=times, atol=at, rtol=rt))
            return Task.process_statevectors(QRC_parameters, states)

    @staticmethod
    def get_embeddings_emulation_thread(xs, num_examples, QRC_parameters, nshots=1000, encoding='position'):
        partial_runner = partial(Embeddings.run_single, xs=xs, QRC_parameters=QRC_parameters, encoding=encoding, nshots=nshots)
        
        with ThreadPoolExecutor() as executor:
            results = list(executor.map(partial_runner, range(num_examples)))
    
        return np.array(results)

    @staticmethod
    def get_embedding_classical(kmers, input_dim, reservoir_dim, activation=np.tanh):
        
        sigma = 1 / np.sqrt(input_dim)
        W = np.random.normal(0, sigma, size=(input_dim, reservoir_dim))
        b = np.random.uniform(-1, 1, size=(reservoir_dim,))
        
        R = activation(kmers @ W + b)
        return R

    @staticmethod
    def get_embedding_fix(kmers, W, b):
        
        R = np.tanh(kmers @ W + b)
        return R
    
    @staticmethod
    def get_embeddings_emulation_process(xs, num_examples, QRC_parameters, nshots=1000, encoding='position', workers=8, assing="probabilistic"):
        partial_runner = partial(Embeddings.run_single, xs=xs, QRC_parameters=QRC_parameters, encoding=encoding, nshots=nshots, assing=assing)
        
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(partial_runner, range(num_examples)))
    
        return np.array(results)
    
    @staticmethod
    def run_batch(indices, xs, QRC_parameters, encoding, nshots):
        return [run_single(i, xs, QRC_parameters, encoding, nshots) for i in indices]
    
    # Função principal com execução paralela em batches
    def get_embeddings_emulation_process_batches(xs, num_examples, QRC_parameters, nshots=1000, batch_size=4, encoding='position'):
        batches = [range(i, min(i + batch_size, num_examples)) for i in range(0, num_examples, batch_size)]
        
        results = []
        with ProcessPoolExecutor() as executor:
            futures = [
                executor.submit(run_batch, batch, xs, QRC_parameters, encoding, nshots)
                for batch in batches
            ]
            for f in futures:
                results.extend(f.result())  # Flatten results as batches retornam listas
        
        return np.array(results)

    @staticmethod
    def run_submission(xs, QRC_parameters, nshots=60, encoding='local', assing="quera"):

        os.environ['ZAPIER_WEBHOOK_KEY'] = "" # Replace with your own magic key here

        dynamics = []
        for x in xs:
            program = Task.build_task(QRC_parameters, x, encoding, assing)

            batch = program.quera.custom().run_async(shots=nshots, RemoteTask=ExclusiveRemoteTask)
            batch.pull() # Blocking, wait until all of the tasks are complete.
            report = batch.report()
            embedding = Task.process_results(QRC_parameters, report)
            dynamics.append(embedding)

        return np.array(dynamics)

    @staticmethod
    def run_submission_parallel(xs, QRC_parameters, nshots=60, encoding='local', assing="quera", prefix="base", output_dir="results2"):

        os.environ['ZAPIER_WEBHOOK_KEY'] = "" # Replace with your own magic key here

        os.makedirs(output_dir, exist_ok=True)
        files = []

        for i, x in enumerate(xs):
            
            filename = f"{prefix}_embedding_{i}.json"
            filepath = os.path.join(output_dir, filename)

            program = Task.build_task(QRC_parameters, x, encoding, assing)
            batch = program.parallelize(25).quera.custom().run_async(shots=int(nshots/4), RemoteTask=ExclusiveRemoteTask)

            bloqade.analog.save(batch, filepath)
            files.append(filepath)
            
        return files

    @staticmethod
    def run_recovery(num_files, QRC_parameters, prefix="base", output_dir="results2", pull=False):

        os.environ['ZAPIER_WEBHOOK_KEY'] = "" # Replace with your own magic key here
        
        dynamics = []
        for i in range(num_files):
            
            filepath = os.path.join(output_dir, f"{prefix}_embedding_{i}.json")
            
            batch = bloqade.analog.load(filepath)
            if pull:
                #batch.pull() # Blocking, wait until all of the tasks are complete.
                batch.fetch() # Blocking, wait until all of the tasks are complete.
                bloqade.analog.save(batch, filepath)
            report = batch.report()
            embedding = Task.process_results_parallel(QRC_parameters, report)
            dynamics.append(embedding)

        return np.array(dynamics)

    def run_submission_batch(xs, QRC_parameters, nshots=50, encoding='local', assing="quera", batch_size=4, safety_distance=25.0):
        
        os.environ['ZAPIER_WEBHOOK_KEY'] = "" # Replace with your own magic key here
        dynamics = []
        
        for i in range(0, len(xs), batch_size):
            xs_chunk = xs[i : i + batch_size]
            
            program = Task.build_task(QRC_parameters, xs_chunk, encoding, assing, safety_distance=safety_distance, batch_size=batch_size)
            batch = program.quera.custom().run_async(shots=nshots, RemoteTask=ExclusiveRemoteTask)
            batch.pull() # Bloqueia até a conclusão das medições

            report = batch.report()
            embedding = Task.process_results_batch(QRC_parameters, report, num_instances=len(xs_chunk))
            dynamics.extend(embedding)

        return np.array(dynamics)
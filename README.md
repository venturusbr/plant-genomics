# Plant Genomics

Benchmarking DNA sequence alignment using k-mer encoding, neural networks, and quantum reservoir computing embeddings.

## Project Structure

```text
plant-genomics/
├── benchmark/       # Jupyter benchmark notebooks
├── dataset/         # Serialized benchmark datasets
├── src/             # Alignment, k-mer, and CRC implementations
├── requirements.txt  # Python dependencies
└── README.md
```

## Installation

Clone the repository and create a virtual environment:

```bash
git clone <repository-url>
cd plant-genomics

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data

The Aquila data required to reproduce the genome-scale results is provided as
`dataset/Aquila_data.zip`. Unzip it before running the benchmark.

## Running the Benchmark

Start Jupyter from the `benchmark` directory:

```bash
cd benchmark
jupyter notebook
```

Open `crc_nn_loc.ipynb` and run the cells in order.

The notebook evaluates sequence-alignment performance for:

- Mismatches
- Insertions
- Deletions
- Overhangs
- Shifts
- Genome-scale sequences

## Dependencies

Main dependencies include:

- NumPy
- SciPy
- scikit-learn
- PyTorch
- Biopython
- Bloqade

Exact versions are specified in `requirements.txt`.

## Notes

The notebook adds `../src` to Python's module search path, so it should be run from the `benchmark` directory.

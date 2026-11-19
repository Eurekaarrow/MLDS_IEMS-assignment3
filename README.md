# MLDS_IEMS Assignment 3 - Federated Learning and Differential Privacy

FedAvg (written from scratch with PyTorch + NumPy) on the 100-client Federated EMNIST subset, a Ray-actor
version of the client updates, and Laplace input perturbation.

## Setup
```
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
```
Put the course data in `data/Assignment3-data/` and convert it once to a pickle-free file:
```
python prepare_data.py        # -> data/femnist.npz
```

## Run
```
python data_stats.py                                   # Part 1.1 (1): class distributions
python fl.py --C 0.1 --E 5 --lr 0.1 --rounds 500 --test --run final_C0.1_s0        # Part 1.1 final model
python fl.py --C 0.05 --E 10 --rounds 500 --run grid_C0.05_E10_s0                 # one C/E grid point
python fl.py --C 0.04 --E 5 --rounds 300 --ray --ray_cpus 4 --ray_gpus 1 --test --run ray_4clients   # Part 1.2
python fl.py --C 0.1 --E 5 --lr 0.1 --rounds 500 --b 0.3 --test --run noise_b0.3_s0   # Part 2, one noise scale
python plots.py part1 --final final_C0.1_s0 ; python plots.py ray ; python plots.py part2
python validate_fl.py                                  # validation tests V1-V11
```
The test set is only evaluated with `--test`, after training, and never used to choose hyper-parameters.

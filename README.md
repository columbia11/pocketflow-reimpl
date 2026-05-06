# PocketFlow-Style 3D Molecular Generation Reimplementation

This repository contains a **from-scratch, paper-oriented reimplementation** of a PocketFlow-style framework for **structure-based 3D molecular generation**.

The goal of this project is not to directly reuse or wrap the official PocketFlow source code, but to independently reconstruct the main modeling ideas described in the paper, including pocket-conditioned autoregressive molecular generation, focal-atom selection, MDN-style position prediction, bond generation, and chemistry-aware validity constraints.

## Project Motivation

PocketFlow is a structure-based molecular generation framework designed to generate ligand molecules inside protein binding pockets. The original method follows an autoregressive generation process, where a ligand is constructed step by step under the condition of a protein pocket.

This project was developed as a research-oriented reproduction attempt. It focuses on understanding and rebuilding the core mechanism of the method rather than simply running the official repository.

The main objectives are:

- Reconstruct the paper's core model design from scratch
- Implement a runnable molecular generation pipeline
- Keep the implementation independent from the official PocketFlow codebase
- Provide a clear engineering structure for further training, improvement, and analysis
- Support local execution on an RTX 5060 GPU environment

## Core Generation Process

The model follows the same high-level autoregressive generation order described in the paper:

```text
a(t) -> r(t) -> e(t)

At each generation step:

a(t): predict the type of the next atom
r(t): predict the 3D position of the next atom
e(t): predict the bonds between the new atom and the existing molecular context

This process is conditioned on both the protein pocket and the partially generated ligand fragment.

Main Modules

The current v3 implementation contains the following major components:

ContextEncoder
FocalNet
AtomFlow
PositionPredictorMDN
BondFlow
Chemistry Constraints
Autoregressive Generator
CLI Interface
1. ContextEncoder

The ContextEncoder encodes the current generation context, including:

Protein pocket atoms
Existing ligand fragment atoms
Atom type information
3D spatial information

Its role is to provide a pocket-conditioned representation for all subsequent generation modules.

2. FocalNet

FocalNet selects a focal atom from the current context.
The focal atom serves as the local generation center for adding the next atom.

This follows the paper's focal-atom-based generation idea.

3. AtomFlow

AtomFlow predicts the type of the next atom conditioned on the encoded context and focal atom.

In the original paper, atom type generation is flow-based.
In this reimplementation, the module is designed as a flow-inspired conditional atom generator while keeping the interface aligned with the original method.

4. PositionPredictorMDN

PositionPredictorMDN predicts the 3D coordinate of the next atom using a Mixture Density Network style design.

It outputs:

mixture weights
Gaussian means
Gaussian scales

The final atom position is sampled from the predicted mixture distribution.

This is one of the key upgrades in v3 compared with earlier prototype versions.

5. BondFlow

BondFlow predicts bond connections between the newly generated atom and the existing molecular context.

The current implementation includes a simplified geometric interaction mechanism inspired by the triangular interaction idea in the paper.

It considers:

distance constraints
focal atom relation
candidate neighbor atoms
bond type prediction
chemical validity filtering
6. Chemistry Constraints

The generation process includes chemistry-aware constraints, including:

valence checking
abnormal bond filtering
distance-based bond constraints
resampling when invalid structures are produced
anti-collapse constraints to improve molecular diversity

These constraints are important for maintaining valid and diverse molecular outputs.

Repository Structure
pocketflow_reimpl_v3/
├── README_zh.md
├── README.md
├── requirements.txt
├── pocketflow_reimpl_v3/
│   ├── cli/
│   │   └── generate.py
│   ├── models/
│   │   ├── context_encoder.py
│   │   ├── focal_net.py
│   │   ├── atom_flow.py
│   │   ├── position_predictor_mdn.py
│   │   ├── bond_flow.py
│   │   └── pocketflow.py
│   ├── chemistry/
│   │   └── constraints.py
│   ├── generation/
│   │   └── generator.py
│   ├── data/
│   │   └── pocket_parser.py
│   └── examples/
│       └── mini_pocket.pdb
└── demo_outputs/
Installation

Create or activate a suitable conda environment.

Example:

conda activate pocketflow5060

Install dependencies:

pip install -r requirements.txt

The project mainly depends on:

PyTorch
NumPy
RDKit
PyYAML
tqdm
Quick Start
CPU Demo
python -m pocketflow_reimpl_v3.cli.generate ^
  --pocket pocketflow_reimpl_v3\examples\mini_pocket.pdb ^
  --num-gen 5 ^
  --out-dir .\demo_outputs_v3 ^
  --device cpu ^
  --max-atoms 12
GPU Demo
python -m pocketflow_reimpl_v3.cli.generate ^
  --pocket pocketflow_reimpl_v3\examples\mini_pocket.pdb ^
  --num-gen 20 ^
  --out-dir .\demo_outputs_v3_gpu ^
  --device cuda:0 ^
  --max-atoms 12

For Linux or macOS, replace ^ with \.

Example:

python -m pocketflow_reimpl_v3.cli.generate \
  --pocket pocketflow_reimpl_v3/examples/mini_pocket.pdb \
  --num-gen 20 \
  --out-dir ./demo_outputs_v3_gpu \
  --device cuda:0 \
  --max-atoms 12
Output Files

After generation, the output directory will contain:

generated.sdf
generated.smi
metrics.json
generated.smi

Contains generated molecules in SMILES format.

generated.sdf

Contains generated molecular structures in SDF format.

metrics.json

Contains basic generation statistics, such as:

{
  "requested": 20,
  "generated": 20,
  "validity": 1.0,
  "uniqueness": 1.0
}
Version Evolution
v1: Basic Prototype

The first version focused on building a minimal runnable pipeline.

It implemented:

basic context encoding
atom generation
position generation
bond generation
simple output writing

The purpose of v1 was to verify that a from-scratch pipeline could run successfully.

v2: Paper-Oriented Structure

The second version moved closer to the paper's structure.

Major improvements included:

clearer five-module design
MDN-style position prediction
simplified triangle interaction in bond generation
more explicit chemistry constraints

However, v2 still suffered from mode collapse and low uniqueness.

v3: Improved Paper-Oriented Reimplementation

The current v3 version improves upon v2 by adding:

stronger sampling diversity
improved MDN position sampling
stronger chemistry-aware constraints
anti-collapse filtering
more stable CPU and GPU execution

In local testing, v3 successfully generated valid and unique demo molecules on both CPU and RTX 5060 GPU.

Difference from the Original Paper

This project aims to reproduce the methodological framework of the paper, but it is not yet a full experimental reproduction.

What is aligned with the paper
Pocket-conditioned generation
Autoregressive generation order: a(t) -> r(t) -> e(t)
Five-module architecture
Focal atom mechanism
MDN-style position prediction
Bond generation with geometric constraints
Chemistry-aware validity checking
What is not yet fully reproduced
Full ZINC pretraining
Full CrossDocked2020 fine-tuning
Exact original neural architecture
Full flow-based atom and bond transformations
Full equivariant message passing
Full triangular attention implementation
Paper-level benchmark results
Current Limitations

The current version is best understood as a research prototype.

It can demonstrate the main generation logic, but it does not yet match the original paper's full performance.

Current limitations include:

no full training pipeline yet
no large-scale ZINC or CrossDocked2020 dataset support yet
simplified geometry modeling
simplified flow modules
limited chemical rule coverage
demo-level generation quality
Future Work

Planned improvements include:

adding a full training pipeline
implementing masked trajectory construction
adding losses for focal, atom, position, and bond prediction
supporting ZINC-style pretraining
supporting CrossDocked-style pocket-ligand fine-tuning
improving equivariant message passing
strengthening geometry-aware bond prediction
adding QED, SA, LogP, and docking-related evaluation metrics
Disclaimer

This repository is an independent educational and research-oriented reimplementation.
It does not contain or depend on the official PocketFlow source code.

The purpose of this project is to better understand the modeling ideas behind structure-based molecular generation and to provide a runnable reproduction framework for further study.

License

This project is for academic learning and research practice.

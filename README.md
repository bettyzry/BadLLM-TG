# BadLLM-TG Project

## Project Introduction

BadLLM-TG is a research project focused on backdoor attacks and defense in Large Language Models (LLMs). This project provides a comprehensive framework for implementing, evaluating, and comparing different types of backdoor attack methods and their corresponding defense strategies. The core functionalities include backdoor attack simulation, defense mechanism implementation, and model robustness evaluation.

## Core Files

### demo_defend.py

`demo_defend.py` is the main demonstration script of the project, used to run backdoor attack and defense experiments. This script provides a complete experimental workflow, including:

- Model loading and configuration
- Attacker and defender initialization
- Dataset loading and processing
- Experiment execution and result recording

#### Key Functions

1. **main(config=None, config_victim=None, config_attacker=None, config_defender=None, config_dataset=None, path=None)**
   - Executes a single attack and defense experiment
   - Loads victim model, attacker, defender, and datasets based on provided configurations
   - Performs attack on the victim model and evaluates results
   - Returns evaluation metrics including Clean Accuracy (CACC) and Attack Success Rate (ASR)

2. **run(config_path=None, victim=None, attacker=None, defender=None, dataset=None, rate=None, runs=5, flag='')**
   - Runs multiple experiments and statistically analyzes results
   - Supports both configuration file and parameter-based initialization
   - Executes experiments multiple times (specified by 'runs' parameter) to ensure statistical significance
   - Calculates average and standard deviation of metrics across runs
   - Outputs detailed results to both console and log files

3. **robustness_experiment(victim, attacker, defender, dataset)**
   - Tests model robustness under different attack rates
   - Iterates through various poison rates [0.35, 0.4, 0.3, 0.15, 0.1, 0.25]
   - Useful for understanding how defense effectiveness changes with attack intensity

#### Usage Examples

Basic usage:
```bash
python demo_defend.py --silence 0
```

Custom experiment with specific parameters:
```python
# In the main section of demo_defend.py
victims = ['plm', 'plm_large']
attackers = ['syntactic']
defenders = ['llmat']
datasets = ['sst-2']
poison_rates = [0.1, 0.2, 0.3, 0.4]
```

The script also supports configuration file-based execution:
```python
for j in jsons:
    run(config_path=j)
```

### llmat_defender.py

`llmat_defender.py` implements a Large Language Model-based Adversarial Training defender (LLMATDefender), which is the core defense component of the project. This defender works through an innovative approach that leverages large language models to identify, analyze, and neutralize backdoor triggers.

#### Core Defense Strategy

The LLMAT defender employs a sophisticated four-stage defense mechanism:

1. **Trigger Pattern Learning**: 
   - Analyzes poisoned samples to identify potential trigger patterns
   - Uses multiple analysis techniques including vocabulary mining, syntactic pattern recognition, and grammatical anomaly detection
   - Implements a learning task that extracts the most probable trigger patterns from poisoned data

2. **Trigger Pattern Optimization**:
   - Iteratively refines identified trigger patterns through feedback loops
   - Uses model predictions to evaluate trigger effectiveness
   - Optimizes triggers to achieve high attack success rates on target labels
   - Continues optimization until 80% of samples are predicted as the target label

3. **Data Generation**:
   - Generates new training data by inserting optimized triggers into clean samples
   - Uses asynchronous processing to handle large datasets efficiently
   - Maintains semantic fluency and grammatical correctness while embedding triggers
   - Ensures every generated sample contains the trigger pattern

4. **Model Retraining**:
   - Retrains the victim model on the generated data to break the association between triggers and target labels
   - Balances the dataset to prevent catastrophic forgetting
   - Uses a combination of generated data and original target samples for effective defense

#### Key Methods

1. **correct(model=None, clean_data=None, poison_data=None)**
   - Main defense method that corrects the victim model
   - Identifies target label from poisoned data
   - Separates data into target and non-target categories
   - Trains the model on poisoned data, then applies trigger generation and retraining
   - Returns the corrected model with reduced backdoor susceptibility

2. **train_dt(target_label, train_xg, target_poison_train)**
   - Trains the trigger generation model
   - Implements Task 1: Learning trigger patterns from poisoned samples
   - Implements Task 2: Iterative optimization of mined trigger patterns
   - Uses large language model (llama3.1:70b) for pattern analysis and optimization
   - Saves conversation history for analysis and reproducibility

3. **dt_generate(poison_data)**
   - Generates new training data with embedded triggers
   - Implements Task 3: Trigger poisoning processing
   - Uses asynchronous processing with concurrency control
   - Processes data in batches for efficiency
   - Parses and validates generated data to ensure proper formatting

4. **chat_with_model(user_input)**
   - Handles communication with the large language model
   - Maintains conversation history for context-aware interactions
   - Implements error handling and logging
   - Uses the llama3.1:70b model with configurable temperature settings

5. **get_target_label(poison_data, model)**
   - Identifies the target label used in backdoor attacks
   - Adds noise to data and trains a model to observe changes in loss and confidence
   - Analyzes statistical patterns to identify the most likely target label
   - Uses percentile-based thresholding to detect anomalous behavior

#### Technical Implementation Details

The LLMAT defender incorporates several advanced techniques:

- **Statistical Analysis**: Uses confidence and loss differences to identify target labels
- **Asynchronous Processing**: Implements concurrent batch processing for efficient data generation
- **Error Handling**: Robust JSON parsing with regex fallback for malformed responses
- **Conversation Management**: Maintains detailed chat history for reproducibility
- **Data Visualization**: Includes plotting capabilities for analyzing defense effectiveness

#### Usage Example

```python
from openbackdoor.defenders import load_defender

# Load the defender
defender = load_defender({"name": "llmat"})

# Apply defense
corrected_model = defender.correct(model, clean_data, poison_data)
```

The defender also supports various configuration options:
```python
defender = LLMATDefender(
    parallel=True,
    threshold=0,
    batch_size=32,
    train=train_config
)
```

#### Experimental Workflow

A typical experimental workflow with the LLMAT defender:

1. **Initial Training**: Train the victim model on poisoned data
2. **Trigger Analysis**: Use LLM to identify and optimize trigger patterns
3. **Data Generation**: Generate new training data with embedded triggers
4. **Defense Training**: Retrain the model on the generated data
5. **Evaluation**: Assess defense effectiveness through clean accuracy and attack success rate

This innovative approach represents a significant advancement in backdoor defense, leveraging the power of large language models to understand and neutralize sophisticated backdoor attacks.

## Project Structure

```
BadLLM-TG/
├── demo_defend.py          # Main demonstration script
├── environment.yml         # Environment configuration file
├── openbackdoor/           # Core module
│   ├── __init__.py
│   ├── attackers/          # Attacker implementations
│   ├── defenders/          # Defender implementations
│   │   ├── defender.py    # Defender base class
│   │   └── llmat_defender.py  # LLMAT defender implementation
│   ├── data/              # Data processing module
│   ├── trainers/          # Trainer module
│   ├── utils/             # Utility functions
│   └── victims/           # Victim models
├── configs/               # Configuration files
├── configs_detail/        # Detailed configuration files
├── data/                  # Datasets
├── datasets/              # Dataset processing
├── checkpoints/           # Model checkpoints
└── results/               # Experimental results
```

## Installation and Configuration

### Environment Requirements

- Python 3.8
- PyTorch 2.4.1
- Transformers 4.21.1
- CUDA 11.8

### Installation Steps

1. Clone the repository:
```bash
git clone [repository-url]
cd BadLLM-TG
```

2. Create and activate conda environment:
```bash
conda env create -f environment.yml
conda activate py38
```

3. Install additional dependencies:
```bash
pip install ollama  # For LLMAT defender
```

## Usage Guide

### Running Basic Experiments

```bash
python demo_defend.py --silence 0
```

### Customizing Experiment Parameters

You can customize experiments by modifying parameters in `demo_defend.py`:

```python
victims = ['plm', 'plm_large']
attackers = ['syntactic']
defenders = ['llmat']
datasets = ['sst-2']
```

### Using LLMAT Defender

The LLMAT defender is the core defense component of the project, used as follows:

```python
from openbackdoor.defenders import load_defender

# Load the defender
defender = load_defender({"name": "llmat"})

# Apply defense
corrected_model = defender.correct(model, clean_data, poison_data)
```

## Experimental Results

Experimental results will be saved in the `results/` directory, including:

- `sum.csv`: Summary results containing average performance under different configurations
- `detail.csv`: Detailed results containing data from each run

## Core Algorithms

### LLMAT Defense Algorithm

The core idea of LLMAT (Large Language Model based Adversarial Training) defense algorithm:

1. **Trigger Identification**: Identify potential trigger patterns by analyzing poisoned samples
2. **Trigger Optimization**: Use large language models to iteratively optimize triggers for better effectiveness
3. **Data Generation**: Insert optimized triggers into clean data to generate new training data
4. **Model Retraining**: Retrain the model on the generated data to break the association between triggers and target labels

This approach can effectively reduce the model's sensitivity to specific triggers and improve model robustness.

## Notes

1. Ensure all necessary dependencies are installed, especially the `ollama` library for the LLMAT defender
2. Before running experiments, make sure you have sufficient computing resources, especially GPU memory
3. Experimental results may vary due to random seeds and hardware configurations
4. To reproduce paper results, please use the same configuration and random seeds

## Citation

If you use this project in your research, please cite the relevant papers.

## License

This project is licensed under the MIT License, see the LICENSE file for details.

## Contact

For questions or suggestions, please contact via:

- Submitting an Issue
- Sending an email to [1427972063@qq.com]

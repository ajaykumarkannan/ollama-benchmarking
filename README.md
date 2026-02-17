# Ollama Benchmark

Benchmark local LLMs on Mac Silicon via Ollama.

## Features

- Auto-detects Mac hardware (chip, cores, memory)
- Benchmarks multiple models with varying prompt lengths
- Measures tokens/second and time-to-first-token
- Exports results to CSV and Markdown

## Usage

```bash
# Benchmark all installed local models
./benchmark_llm.py

# Benchmark specific models
./benchmark_llm.py --models llama3.2:3b mistral:7b

# Pull and benchmark default models
./benchmark_llm.py --pull-defaults

# Output as JSON
./benchmark_llm.py --json
```

## Controls

- **Ctrl-C**: Skip current model
- **Ctrl-C × 2**: Exit script (within 2 seconds)

## Requirements

- macOS with Apple Silicon
- [Ollama](https://ollama.ai) installed and running
- Python 3.10+
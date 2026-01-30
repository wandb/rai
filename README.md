# Responsible AI with W&B Weave - Prototype

A comprehensive prototype for implementing Responsible AI workflows using Weights & Biases Weave.

## Features

### Pre-work Phase
- **Golden Prompt Datasets**: Create foundational datasets for grounding future app development
- **Cost & Token Tracking**: Configure and monitor model costs with Weave integration

### Phase 1: Build
- **Application Interface**: Create new projects with team management
- **Weave Integration**: Wrap function calls to Weave with trace endpoints
- **Testing Interface**: Initial testing and validation tools

### Phase 2: Evaluate  
- **Test Recommendations**: Pull example datasets from W&B Registry
- **Completions Dataset**: Create Q&A datasets with business user input
- **Evaluation Scripts**: Generate evaluation scripts with cost, token, and latency metrics
- **Scoring**: Use Weave scorers and custom local scoring options

### Phase 3: Finalize
- **Conversation Flow**: Interactive chat interface for model testing and validation

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys
```

3. Run the application:
```bash
streamlit run app.py
```

## Usage

Navigate through the different phases using the sidebar:

1. **Pre-work**: Set up your golden datasets and cost tracking
2. **Build**: Create applications and integrate with Weave
3. **Evaluate**: Run tests and create evaluation datasets
4. **Finalize**: Test your models through conversation flows

## Architecture

The prototype is built with:
- **Streamlit**: Web interface and user experience
- **W&B Weave**: ML experiment tracking and evaluation
- **Pandas**: Data manipulation and analysis
- **Plotly**: Interactive visualizations

## Contributing

This is a prototype for demonstrating RAI workflows with Weave. Extend and customize based on your specific use cases.

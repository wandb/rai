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

## Prerequisites

1. Python 3.8+
2. W&B account: https://wandb.ai
3. OpenAI API key (optional but recommended)

## Configuration

Create your `.env` file from the template:

```bash
cp .env.template .env
```

Edit `.env` and add your keys:

```bash
WANDB_API_KEY=your_actual_wandb_api_key
WANDB_TEAM_NAME=your_wandb_team_name
WANDB_PROJECT_NAME=responsible-ai-prototype
OPENAI_API_KEY=your_actual_openai_api_key
```

How to get keys:

1. W&B API key: https://wandb.ai/settings
2. OpenAI API key: https://platform.openai.com/api-keys
3. W&B team name: `https://wandb.ai/[YOUR_TEAM_NAME]/projects`

## Running the app

Option 1: Quick start

```bash
pip install -r requirements.txt
python run_app.py
```

Option 2: Direct Streamlit

```bash
pip install -r requirements.txt
streamlit run app.py
```

Option 3: Setup local scorers (advanced)

```bash
pip install -r requirements.txt
python setup_scorers.py
```

Option 4: Demo mode (no API keys)

```bash
python demo_walkthrough.py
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

## Weave local scorers

Automatic setup:

```bash
python setup_scorers.py
```

Manual setup:

```bash
pip install "transformers>=4.46.0" "torch>=2.0.0" "tokenizers>=0.15.0,<=0.20.3"
```

Available local scorers:

- WeaveToxicityScorerV1
- WeaveBiasScorerV1
- WeaveContextRelevanceScorerV1
- WeaveTrustScorerV1

Troubleshooting:

- If you see "ModernBERT not recognized", run `python setup_scorers.py` and restart your environment.

## Troubleshooting

Common issues:

1. "Configuration error": check `.env` API keys
2. "Weave not initialized": verify W&B API key and team name
3. "OpenAI not configured": add OPENAI_API_KEY to `.env`
4. Import errors: run `pip install -r requirements.txt`

## Learn more

- https://weave-docs.wandb.ai/
- https://weave-docs.wandb.ai/guides/evaluation/
- https://weave-docs.wandb.ai/tutorial-eval/
- https://weave-docs.wandb.ai/guides/tracking/tracing/

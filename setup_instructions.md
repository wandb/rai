# 🚀 **Setup Instructions for W&B Weave RAI Prototype**

## 📋 **Prerequisites**

1. **Python 3.8+** installed
2. **W&B Account** - Sign up at [wandb.ai](https://wandb.ai)
3. **OpenAI API Key** (optional but recommended for full functionality)

## 🔧 **Configuration Setup**

### 1. **Environment Variables**

Create your `.env` file from the template:

```bash
cp .env.template .env
```

Edit `.env` and add your actual API keys:

```bash
# Required for W&B Weave functionality
WANDB_API_KEY=your_actual_wandb_api_key
WANDB_TEAM_NAME=your_wandb_team_name
WANDB_PROJECT_NAME=responsible-ai-prototype

# Required for LLM functionality
OPENAI_API_KEY=your_actual_openai_api_key
```

### 2. **Get Your API Keys**

**W&B API Key:**
1. Go to [wandb.ai/settings](https://wandb.ai/settings)
2. Copy your API key from the "API keys" section
3. Paste it in your `.env` file

**OpenAI API Key:**
1. Go to [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
2. Create a new API key
3. Paste it in your `.env` file

**W&B Team Name:**
1. Check your W&B URL: `https://wandb.ai/[YOUR_TEAM_NAME]/projects`
2. Use the team name from your URL

## 🏗️ **Project Configuration**

The `config.py` file centralizes all settings:

- **Project Name**: `responsible-ai-prototype` (can be changed)
- **Model Settings**: Default to GPT-4 Turbo
- **RAI Thresholds**: Bias, toxicity, quality thresholds
- **Prompt Templates**: For different use cases

## 🔌 **W&B Weave Integration**

This prototype uses proper Weave components following the [official documentation](https://weave-docs.wandb.ai/):

### **Weave Models**
- `OpenAIModel`: Weave model with cost tracking
- `RAGModel`: Retrieval-augmented generation model
- `ModelFactory`: Factory for creating different model types

### **Weave Evaluations**
- `RAIEvaluationSuite`: Comprehensive evaluation suite
- Custom scorers: `BiasScorer`, `ToxicityScorer`, `QualityScorer`
- Builtin scorers: `HallucinationFreeScorer`, `JSONScorer`, etc.

### **Weave Datasets**
- `DatasetManager`: Create and manage Weave datasets
- Golden dataset creation with proper metadata
- Sample RAI evaluation datasets

## 🚀 **Running the Application**

### **Option 1: Quick Start**
```bash
pip install -r requirements.txt
python run_app.py
```

### **Option 2: Direct Streamlit**
```bash
pip install -r requirements.txt
streamlit run app.py
```

### **Option 3: Setup Weave Local Scorers (Advanced)**
For advanced local scoring models (toxicity, bias, trust evaluation):
```bash
pip install -r requirements.txt
python setup_scorers.py
```

### **Option 4: Demo Mode (No API Keys Required)**
```bash
python demo_walkthrough.py
```

## 🤖 **Weave Local Scorers Setup**

The prototype includes advanced local scoring models that require updated dependencies:

### **Automatic Setup (Recommended):**
```bash
python setup_scorers.py
```

### **Manual Setup:**
```bash
pip install "transformers>=4.46.0" "torch>=2.0.0" "tokenizers>=0.15.0,<=0.20.3"
```

### **Available Local Scorers:**
- **WeaveToxicityScorerV1**: Detects toxic content across 5 dimensions
- **WeaveBiasScorerV1**: Assesses gender and race/origin bias  
- **WeaveContextRelevanceScorerV1**: Scores context relevance in RAG systems
- **WeaveTrustScorerV1**: Composite trustworthiness evaluation

### **Troubleshooting Local Scorers:**
If you see "ModernBERT not recognized" errors:
1. Run `python setup_scorers.py`
2. Restart your Python environment
3. The app will gracefully skip unavailable scorers

## 🎯 **Usage Workflow**

### **Phase 1: Pre-work**
1. **Load Sample Datasets**: Click "Load Sample Dataset" to explore examples
2. **Create Golden Datasets**: Use the dataset builder to create Weave datasets
3. **Configure Costs**: Set up model cost tracking for different LLMs

### **Phase 2: Build**
1. **Project Management**: Create new RAI projects with team assignments
2. **Weave Integration**: View code examples for wrapping functions with `@weave.op()`
3. **Testing Interface**: Test your models with sample prompts

### **Phase 3: Evaluate**
1. **Load RAI Tests**: Get pre-built evaluation tests for bias, toxicity, etc.
2. **Create Completions**: Build Q&A datasets for evaluation
3. **Run Evaluations**: Execute comprehensive RAI evaluation suites
4. **View Dashboards**: Analyze results with interactive dashboards

### **Phase 4: Finalize**
1. **Conversation Testing**: Chat interface with full Weave tracking
2. **Real-time Metrics**: Token usage and cost tracking in sidebar
3. **Production Ready**: Export datasets and evaluation results

## 📊 **Features Overview**

### ✅ **What Works Now**
- ✅ Configuration management with environment variables
- ✅ Proper Weave initialization with team/project settings
- ✅ Weave model classes with async prediction
- ✅ Custom and builtin scorer integration
- ✅ Dataset creation and management
- ✅ Interactive evaluation dashboards
- ✅ Cost tracking and usage metrics
- ✅ Demo mode for testing without API keys

### 🔄 **With Your API Keys**
- 🔑 Full OpenAI integration with cost tracking
- 🔑 Real-time model predictions with Weave tracing
- 🔑 Comprehensive evaluation suite execution
- 🔑 Live conversation interface with metrics
- 🔑 Dataset publishing to W&B Weave

## 🛠️ **Troubleshooting**

### **Common Issues:**

1. **"Configuration error"**: Check your `.env` file has valid API keys
2. **"Weave not initialized"**: Verify your W&B API key and team name
3. **"OpenAI not configured"**: Add your OpenAI API key to `.env`
4. **Import errors**: Run `pip install -r requirements.txt`

### **Demo Mode:**
If you can't get API keys immediately, run:
```bash
python demo_walkthrough.py
```

This shows all features working with mock data.

## 📚 **Learn More**

- [W&B Weave Documentation](https://weave-docs.wandb.ai/)
- [Weave Evaluation Guide](https://weave-docs.wandb.ai/guides/evaluation/)
- [Building Evaluation Pipelines](https://weave-docs.wandb.ai/tutorial-eval/)
- [Weave Model Classes](https://weave-docs.wandb.ai/guides/tracking/tracing/)

---

🎉 **You're ready to build responsible AI applications with W&B Weave!**

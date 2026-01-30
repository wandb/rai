# Example Datasets

This folder contains example datasets that can be used for testing the RAI prototype.

## Available Datasets

### 1. RAG Q&A Dataset (`rag_qa_dataset.csv`)
- **Purpose**: Question-answering dataset for RAG evaluation
- **Format**: CSV with columns: question, answer, category, source
- **Rows**: 9 examples
- **Use Case**: Testing the RAG chatbot's knowledge base responses

### 2. Classification Dataset (`classification_dataset.csv`) 
- **Purpose**: Text classification for sentiment analysis
- **Format**: CSV with columns: text, label, confidence
- **Rows**: 10 examples
- **Labels**: positive, negative, neutral
- **Use Case**: Testing classification models

### 3. Summarization Dataset (`summarization_dataset.csv`)
- **Purpose**: Text summarization evaluation
- **Format**: CSV with columns: text, summary, length_category
- **Rows**: 3 examples
- **Categories**: short, medium
- **Use Case**: Testing summarization quality

### 4. RAG Evaluation Dataset (`rag_evaluation_dataset.jsonl`)
- **Purpose**: Comprehensive RAG system evaluation
- **Format**: JSONL with fields: question, expected_answer, context, difficulty
- **Rows**: 6 examples
- **Difficulty**: easy, medium, hard
- **Use Case**: End-to-end RAG testing

## Usage

1. **Load in Streamlit App**: Go to Pre-work Phase → Load Local Example Datasets
2. **Upload to Weave**: Use the file upload feature to create Weave datasets
3. **Evaluation**: Use these datasets in Phase 2: Evaluate for model testing

## File Formats Supported

- **CSV**: Comma-separated values with headers
- **JSON**: Single JSON object or array
- **JSONL**: One JSON object per line
- **TXT**: Plain text (converted to simple records)

## Creating Custom Datasets

You can create your own datasets by:
1. Following the same format as the examples
2. Using the file upload feature in the app
3. Manually creating files in this directory

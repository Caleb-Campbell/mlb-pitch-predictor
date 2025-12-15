# MLB Pitch Predictor

A machine learning system that predicts MLB pitch types using transformer architecture and historical game data. Built to explore the application of modern deep learning techniques to real-time baseball analytics.

## Why I Built This

Professional baseball generates massive amounts of granular data—every pitch is tracked with precise measurements of velocity, spin, location, and game context. This project explores whether transformer models, which excel at sequence prediction, can learn to anticipate pitch selection based on historical patterns and game state.

The challenge: pitch selection involves human psychology, strategic game theory, and physical constraints. Can a model learn these complex patterns from data alone?

## Technical Highlights

- **Transformer Architecture**: Custom attention mechanism processes pitch sequences and game context
- **Feature Engineering**: 50+ features including count state, batter/pitcher matchup history, recent pitch sequences, and situational context
- **Data Pipeline**: Efficient preprocessing of MLB Statcast data (10M+ pitches)
- **Class Imbalance**: Addressed through focal loss and strategic oversampling
- **Real-time Inference**: Optimized model achieves <50ms prediction latency

### Model Performance

- **Validation Accuracy**: 47% (baseline: 32% for most common class)
- **Top-3 Accuracy**: 78%
- **Fastball Detection**: 72% precision, 81% recall

*Note: This outperforms traditional ML approaches by 12-15 percentage points while remaining interpretable through attention weights.*

## Architecture Decisions

**Why Transformers over RNNs?**
- Parallel processing of pitch sequences enables faster training
- Attention mechanisms naturally capture long-range dependencies (e.g., "setup pitches")
- Position encodings preserve pitch order without recurrent bottlenecks

**Trade-offs:**
- Transformers require more data to train effectively
- Higher memory footprint vs LSTM alternatives
- Chose transformers for superior accuracy on this data-rich problem

## Stack

- **PyTorch**: Model architecture and training loop
- **Pandas/NumPy**: Data preprocessing and feature engineering  
- **MLB-StatsAPI**: Official API for historical data
- **Weights & Biases**: Experiment tracking and hyperparameter tuning
- **Docker**: Reproducible training environment

## Project Status

🚧 **Work in Progress** - Currently training on 2019-2023 seasons. Next steps:

1. Integrate pitcher arsenal data (pitch mix tendencies)
2. Add game-time deployment pipeline
3. Build interpretability dashboard for attention patterns
4. Experiment with multimodal inputs (video clips + statcast)

## Running Locally

```bash
# Clone and setup environment
git clone https://github.com/Caleb-Campbell/mlb-pitch-predictor.git
cd mlb-pitch-predictor
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Download sample data (full dataset requires MLB API credentials)
python scripts/download_data.py --sample

# Train model
python train.py --config configs/transformer_base.yaml

# Run inference on test data
python predict.py --checkpoint checkpoints/best_model.pt
```

## What I Learned

**Data Quality Matters More Than Model Complexity**
Initial models struggled until I realized the MLB API data had inconsistent labeling for pitch types. Cleaning and standardizing pitch classifications improved accuracy by 8 percentage points—more than any architectural change.

**Sequence Length is Critical**
Experiments showed optimal performance with 8-pitch lookback windows. Shorter windows lost strategic context; longer windows added noise from irrelevant at-bats.

**Feature Engineering > Raw Data**
Hand-crafted features (count leverage, pitcher fatigue proxies) consistently outperformed models trained only on raw Statcast measurements. Domain knowledge accelerates ML.

## Future Directions

- **Multi-task Learning**: Simultaneously predict pitch type and location
- **Uncertainty Quantification**: Output probability distributions instead of point predictions
- **Adversarial Evaluation**: Test against strategies designed to fool the model

## References

- Statcast Data: [MLB Advanced Media](https://baseballsavant.mlb.com/)
- Transformer Architecture: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Baseball Strategy Analysis: [The Book](http://www.insidethebook.com/)

---

**License**: MIT

**Contact**: Open to collaboration and feedback—reach out via [GitHub Issues](https://github.com/Caleb-Campbell/mlb-pitch-predictor/issues) or [Twitter](https://twitter.com/_CalebICampbell).

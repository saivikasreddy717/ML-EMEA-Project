# 🎯 Digit Classification from Audio

**Simple, smart digit recognition using multiple approaches.**

## 🚀 Quick Start

```bash
# Setup
python -m venv .venv && . .venv/Scripts/activate  # Windows
pip install -r requirements.txt

# Set OpenAI API key (optional)
set OPENAI_API_KEY=your_key_here  # Windows
# export OPENAI_API_KEY=your_key_here  # Linux/Mac

# Try the demo first
python predict_hybrid.py --demo

# Smart prediction (auto-chooses best approach)
python predict_hybrid.py audio_file.wav

# Check what's available
python predict_hybrid.py --status
```

## 🧠 How It Works

The system automatically chooses the best approach:

1. **🔍 Traditional ML** (fast, free) - if confident enough
2. **🤖 OpenAI LLM** (accurate) - if traditional ML has low confidence  
3. **🔊 Local Whisper** (offline) - if OpenAI fails

## 📁 Project Structure

```
├── predict_hybrid.py          # Main script (smart prediction + demo)
├── predict.py                 # Traditional ML only
├── predict_llm.py            # LLM only
├── src/
│   ├── llm_model.py          # LLM classifiers
│   ├── features.py            # Audio feature extraction
│   └── model.py              # Traditional ML model
└── data/                     # Audio dataset
```

## 💡 Usage Examples

```bash
# Run demo with sample audio
python predict_hybrid.py --demo

# Auto-select best approach (recommended)
python predict_hybrid.py audio_file.wav

# Force specific approach
python predict_hybrid.py --force traditional audio_file.wav
python predict_hybrid.py --force llm audio_file.wav
python predict_hybrid.py --force local audio_file.wav

# Check system status
python predict_hybrid.py --status
```

## 💰 Cost Comparison

| Approach | Cost per 100 files | Speed | Accuracy |
|----------|-------------------|-------|----------|
| Traditional ML | $0.00 | ⚡ Fast | 📊 Good |
| OpenAI LLM | $0.60 | 🐌 Slow | 🎯 Excellent |
| Smart Hybrid | ~$0.12 | ⚡ Smart | 🎯 Best |

## 🔧 Configuration

Copy `config.env.example` to `.env` and add your OpenAI API key:

```bash
cp config.env.example .env
# Edit .env with your API key
```

## 📚 When to Use What

- **🔄 Production**: Use `predict_hybrid.py` (auto-optimization)
- **💰 Cost-sensitive**: Use `--force traditional` (free, fast)
- **🎯 Research**: Use `--force llm` (best accuracy)
- **🌐 Offline**: Use `--force local` (no internet needed)

## 🎯 Key Benefits

- **Simple**: One script does everything
- **Smart**: Automatically chooses best approach
- **Cost-effective**: Uses expensive LLM only when needed
- **Reliable**: Multiple fallback options
- **Fast**: Traditional ML for easy cases

## 🚨 Requirements

- Python 3.8+
- Audio files (WAV format)
- OpenAI API key (optional, for LLM approach)

## 🎮 Getting Started

1. **Install dependencies**: `pip install -r requirements.txt`
2. **Try the demo**: `python predict_hybrid.py --demo`
3. **Check status**: `python predict_hybrid.py --status`
4. **Make predictions**: `python predict_hybrid.py audio_file.wav`

That's it! The system is designed to be simple and just work. 🎉


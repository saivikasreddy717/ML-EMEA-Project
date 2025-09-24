#!/usr/bin/env python3
"""
Smart digit prediction - automatically chooses the best approach.
"""

import os
import sys
import argparse
import time
from pathlib import Path
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Import required modules
try:
    from llm_model import LLMDigitClassifier, LocalWhisperClassifier
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False

try:
    from features import extract_features
    import joblib
    TRADITIONAL_ML_AVAILABLE = True
except ImportError:
    TRADITIONAL_ML_AVAILABLE = False

class SmartClassifier:
    """
    Smart classifier that automatically chooses the best approach:
    1. Traditional ML (fast, free) - if confident enough
    2. OpenAI LLM (accurate) - if traditional ML has low confidence
    3. Local Whisper (offline) - if OpenAI fails
    """
    
    def __init__(self, confidence_threshold=0.7):
        self.confidence_threshold = confidence_threshold
        self.api_key = os.getenv("OPENAI_API_KEY")
        
        # Initialize components
        self.traditional_model = None
        self.llm_classifier = None
        self.local_whisper = None
        
        self._setup()
    
    def _setup(self):
        """Setup available approaches."""
        
        # Traditional ML
        if TRADITIONAL_ML_AVAILABLE:
            model_path = "models/digit_classifier.joblib"
            if Path(model_path).exists():
                try:
                    self.traditional_model = joblib.load(model_path)
                    print("✅ Traditional ML ready")
                except:
                    pass
        
        # OpenAI LLM
        if LLM_AVAILABLE and self.api_key:
            try:
                self.llm_classifier = LLMDigitClassifier(api_key=self.api_key)
                print("✅ OpenAI LLM ready")
            except:
                pass
        
        # Local Whisper
        if LLM_AVAILABLE:
            try:
                self.local_whisper = LocalWhisperClassifier()
                print("✅ Local Whisper ready")
            except:
                pass
    
    def predict(self, audio_file, force_approach=None):
        """Predict digit using best available approach."""
        
        if force_approach:
            return self._predict_with_approach(audio_file, force_approach)
        
        # Auto-select best approach
        return self._smart_predict(audio_file)
    
    def _predict_with_approach(self, audio_file, approach):
        """Force specific approach."""
        if approach == "traditional":
            return self._predict_traditional(audio_file)
        elif approach == "llm":
            return self._predict_llm(audio_file)
        elif approach == "local":
            return self._predict_local(audio_file)
        else:
            return {"success": False, "error": f"Unknown approach: {approach}"}
    
    def _smart_predict(self, audio_file):
        """Smart prediction that chooses best approach."""
        
        # Step 1: Try traditional ML first
        if self.traditional_model:
            result = self._predict_traditional(audio_file)
            if result["success"] and result["confidence"] >= self.confidence_threshold:
                result["approach"] = "traditional"
                result["decision"] = "high_confidence"
                return result
        
        # Step 2: Try OpenAI LLM
        if self.llm_classifier:
            result = self._predict_llm(audio_file)
            if result["success"]:
                result["approach"] = "llm"
                result["decision"] = "llm_fallback"
                return result
        
        # Step 3: Try local Whisper
        if self.local_whisper:
            result = self._predict_local(audio_file)
            if result["success"]:
                result["approach"] = "local"
                result["decision"] = "local_fallback"
                return result
        
        # All approaches failed
        return {"success": False, "error": "All approaches failed"}
    
    def _predict_traditional(self, audio_file):
        """Predict using traditional ML."""
        if not self.traditional_model:
            return {"success": False, "error": "Traditional ML not available"}
        
        try:
            start_time = time.time()
            features = extract_features(audio_file)
            
            if features is None:
                return {"success": False, "error": "Feature extraction failed"}
            
            prediction = self.traditional_model.predict([features])[0]
            probabilities = self.traditional_model.predict_proba([features])[0]
            confidence = max(probabilities)
            
            return {
                "success": True,
                "predicted_digit": str(prediction),
                "confidence": confidence,
                "processing_time": time.time() - start_time,
                "cost": 0.0
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _predict_llm(self, audio_file):
        """Predict using OpenAI LLM."""
        if not self.llm_classifier:
            return {"success": False, "error": "OpenAI LLM not available"}
        
        try:
            start_time = time.time()
            result = self.llm_classifier.predict(audio_file)
            result["processing_time"] = time.time() - start_time
            result["cost"] = 0.006
            return result
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _predict_local(self, audio_file):
        """Predict using local Whisper."""
        if not self.local_whisper:
            return {"success": False, "error": "Local Whisper not available"}
        
        try:
            start_time = time.time()
            result = self.local_whisper.predict(audio_file)
            result["processing_time"] = time.time() - start_time
            result["cost"] = 0.0
            return result
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def get_status(self):
        """Get status of available approaches."""
        return {
            "traditional_ml": self.traditional_model is not None,
            "openai_llm": self.llm_classifier is not None,
            "local_whisper": self.local_whisper is not None,
            "confidence_threshold": self.confidence_threshold
        }
    
    def demo(self):
        """Run a simple demo with sample audio."""
        print("\n🎯 Smart Classifier Demo")
        print("=" * 40)
        
        # Check for API key
        if not self.api_key:
            print("⚠️  OpenAI API key not set. LLM approach will use local Whisper only.")
            print("   Set OPENAI_API_KEY environment variable for full functionality.")
        
        # Show status
        print("\n📊 Available Approaches:")
        status = self.get_status()
        for approach, available in status.items():
            if approach != "confidence_threshold":
                icon = "✅" if available else "❌"
                print(f"  {icon} {approach.replace('_', ' ').title()}")
        
        print(f"\n🎯 Confidence threshold: {status['confidence_threshold']}")
        
        # Show cost estimates
        print(f"\n💰 Cost Estimates (per 100 files):")
        print("-" * 40)
        print("  Traditional: $0.00")
        print("  LLM: $0.60")
        print("  Local: $0.00")
        print("  Hybrid: ~$0.12")
        
        # Try to find sample audio
        sample_audio = self._find_sample_audio()
        if sample_audio:
            print(f"\n🎵 Found sample audio: {sample_audio.name}")
            
            # Test auto-selection
            print("\n🧠 Testing auto-selection...")
            result = self.predict(str(sample_audio))
            
            if result["success"]:
                print(f"✅ Success! Digit: {result['predicted_digit']}")
                print(f"🎯 Approach: {result['approach']}")
                print(f"⏱️  Time: {result.get('processing_time', 'N/A'):.3f}s")
                print(f"💰 Cost: ${result.get('cost', 0):.3f}")
                
                if "decision" in result:
                    print(f"🧠 Decision: {result['decision']}")
            else:
                print(f"❌ Failed: {result.get('error', 'Unknown error')}")
        
        print("\n🎯 Demo completed!")
        print("\n💡 Usage:")
        print("  python predict_hybrid.py audio_file.wav              # Auto-select")
        print("  python predict_hybrid.py --force traditional audio_file.wav")
        print("  python predict_hybrid.py --force llm audio_file.wav")
        print("  python predict_hybrid.py --force local audio_file.wav")
        print("  python predict_hybrid.py --status                    # Show status")
    
    def _find_sample_audio(self):
        """Find a sample audio file for demo."""
        search_paths = ["data/fsdd/recordings", "data/recordings", "."]
        
        for search_path in search_paths:
            if Path(search_path).exists():
                audio_files = list(Path(search_path).glob("*.wav"))[:1]
                if audio_files:
                    return audio_files[0]
        return None

def main():
    parser = argparse.ArgumentParser(
        description="Smart digit prediction - automatically chooses the best approach",
        epilog="""
Examples:
  python predict_hybrid.py audio_file.wav              # Auto-select best approach
  python predict_hybrid.py --batch data/fsdd/recordings/
  python predict_hybrid.py --force traditional audio_file.wav  # Force traditional ML
  python predict_hybrid.py --force llm audio_file.wav          # Force OpenAI LLM
  python predict_hybrid.py --force local audio_file.wav        # Force local Whisper
  python predict_hybrid.py --status                    # Show available approaches
  python predict_hybrid.py --demo                      # Run demo
        """
    )
    
    parser.add_argument(
        "audio_path",
        nargs="?",
        help="Path to audio file for prediction"
    )

    parser.add_argument(
        "--batch",
        help="Directory of .wav files to process in batch"
    )
    
    parser.add_argument(
        "--force",
        choices=["traditional", "llm", "local"],
        help="Force specific approach instead of auto-selection"
    )
    
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show status of available approaches"
    )
    
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample audio"
    )
    
    parser.add_argument(
        "--output",
        help="Output file for results (JSON format)"
    )
    
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Confidence threshold for traditional ML (default: 0.7)"
    )
    
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local Whisper for all predictions (no OpenAI API calls)"
    )
    
    args = parser.parse_args()
    
    # Initialize classifier
    try:
        print("🤖 Initializing smart classifier...")
        classifier = SmartClassifier(confidence_threshold=args.threshold)
        print("✅ Ready!")
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    # Batch mode
    if args.batch:
        batch_dir = Path(args.batch)
        if not batch_dir.exists() or not batch_dir.is_dir():
            print(f"❌ Error: Directory '{batch_dir}' not found")
            return 1
        wav_files = sorted(batch_dir.glob("*.wav"))
        if not wav_files:
            print(f"❌ No .wav files found in {batch_dir}")
            return 1
        print(f"🔎 Found {len(wav_files)} .wav files in {batch_dir}")
        results = []
        correct = 0
        total = 0
        for wav in wav_files:
            if args.local:
                result = classifier._predict_local(str(wav))
            else:
                result = classifier.predict(str(wav), force_approach=args.force)
            # Try to extract ground truth from filename (e.g. 3_george_17.wav)
            gt_digit = wav.name.split('_')[0] if '_' in wav.name else None
            result['file'] = str(wav)
            result['ground_truth'] = gt_digit
            results.append(result)
            pred = result.get('predicted_digit')
            if gt_digit is not None and pred is not None and pred.isdigit():
                if pred == gt_digit:
                    correct += 1
                total += 1
            print(f"{wav.name}: predicted={pred} ground_truth={gt_digit} approach={result.get('approach')}")

        if total > 0:
            acc = correct / total * 100
            print(f"\n✅ Accuracy: {correct}/{total} = {acc:.2f}%")
        else:
            print("\n(No ground truth found in filenames for accuracy calculation)")

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n💾 Results saved to {args.output}")
        return 0
    
    # Run demo if requested
    if args.demo:
        classifier.demo()
        return 0
    
    # Show status if requested
    if args.status:
        print("\n📊 Available Approaches:")
        print("=" * 40)
        
        status = classifier.get_status()
        for approach, available in status.items():
            if approach != "confidence_threshold":
                icon = "✅" if available else "❌"
                print(f"  {icon} {approach.replace('_', ' ').title()}")
        
        print(f"\n🎯 Confidence threshold: {status['confidence_threshold']}")
        
        # Show cost estimates
        print(f"\n💰 Cost Estimates (per 100 files):")
        print("-" * 40)
        print("  Traditional: $0.00")
        print("  LLM: $0.60")
        print("  Local: $0.00")
        print("  Hybrid: ~$0.12")
        
        return 0
    
    # Check if audio path is provided
    if not args.audio_path:
        print("❌ Error: Audio path is required (unless using --status or --demo)")
        print("💡 Try: python predict_hybrid.py --demo")
        return 1
    
    # Check if audio file exists
    audio_path = Path(args.audio_path)
    if not audio_path.exists():
        print(f"❌ Error: Audio file '{audio_path}' not found")
        return 1
    
    print(f"🎵 Processing: {audio_path.name}")
    
    # Make prediction
    if args.force:
        print(f"🔒 Using approach: {args.force}")
        result = classifier.predict(str(audio_path), force_approach=args.force)
    else:
        print("🧠 Auto-selecting best approach...")
        result = classifier.predict(str(audio_path))
    
    # Display results
    if result["success"]:
        print(f"\n✅ Success!")
        print(f"🔢 Digit: {result['predicted_digit']}")
        print(f"🎯 Approach: {result['approach']}")
        print(f"⏱️  Time: {result.get('processing_time', 'N/A'):.3f}s")
        print(f"💰 Cost: ${result.get('cost', 0):.3f}")
        
        if "decision" in result:
            print(f"🧠 Decision: {result['decision']}")
        
        # Show additional details
        if result["approach"] == "traditional":
            print(f"📊 Confidence: {result.get('confidence', 'N/A'):.3f}")
        elif result["approach"] in ["llm", "local"]:
            print(f"📝 Transcription: '{result.get('transcription', 'N/A')}'")
        
    else:
        print(f"\n❌ Failed: {result.get('error', 'Unknown error')}")
    
    # Save results if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2, default=str)
        print(f"\n💾 Results saved to {args.output}")
    
    return 0

if __name__ == "__main__":
    exit(main())

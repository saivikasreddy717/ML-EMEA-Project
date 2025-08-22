#!/usr/bin/env python3
"""
LLM-based digit prediction from audio files.
Uses OpenAI Whisper for transcription and GPT for classification.
"""

import os
import sys
import argparse
from pathlib import Path
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from llm_model import LLMDigitClassifier, LocalWhisperClassifier

def main():
    parser = argparse.ArgumentParser(
        description="Predict spoken digits using LLM-based approach",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict_llm.py audio_file.wav
  python predict_llm.py --local audio_file.wav
  python predict_llm.py --batch audio_folder/
  python predict_llm.py --compare audio_file.wav  # Compare LLM vs traditional ML
        """
    )
    
    parser.add_argument(
        "audio_path",
        help="Path to audio file or directory for batch processing"
    )
    
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local Whisper model instead of OpenAI API (requires openai-whisper package)"
    )
    
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all audio files in the specified directory"
    )
    
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare LLM approach with traditional ML approach"
    )
    
    parser.add_argument(
        "--output",
        help="Output file for results (JSON format)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Check if audio path exists
    audio_path = Path(args.audio_path)
    if not audio_path.exists():
        print(f"❌ Error: Audio path '{audio_path}' does not exist")
        return 1
    
    # Check for API key if not using local mode
    if not args.local:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ Error: OPENAI_API_KEY environment variable not set")
            print("Please set your OpenAI API key or use --local flag")
            return 1
    
    # Initialize classifier
    try:
        if args.local:
            print("🤖 Initializing local Whisper classifier...")
            classifier = LocalWhisperClassifier()
            print("✅ Local classifier initialized")
        else:
            print("🤖 Initializing OpenAI LLM classifier...")
            classifier = LLMDigitClassifier()
            print("✅ OpenAI classifier initialized")
    except Exception as e:
        print(f"❌ Error initializing classifier: {e}")
        return 1
    
    # Process audio files
    if args.batch and audio_path.is_dir():
        print(f"📁 Processing directory: {audio_path}")
        audio_files = list(audio_path.glob("*.wav")) + list(audio_path.glob("*.mp3"))
        
        if not audio_files:
            print("❌ No audio files found in directory")
            return 1
        
        print(f"🎵 Found {len(audio_files)} audio files")
        
        results = []
        for audio_file in audio_files:
            print(f"\n🔍 Processing: {audio_file.name}")
            result = classifier.predict(str(audio_file))
            result['filename'] = audio_file.name
            results.append(result)
            
            if args.verbose:
                print(f"  Transcription: {result.get('transcription', 'N/A')}")
                print(f"  Predicted: {result.get('predicted_digit', 'N/A')}")
                print(f"  Confidence: {result.get('confidence', 'N/A')}")
        
        # Summary
        successful = sum(1 for r in results if r.get('success', False))
        print(f"\n📊 Summary: {successful}/{len(results)} files processed successfully")
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"💾 Results saved to {args.output}")
    
    else:
        # Single file processing
        if not audio_path.is_file():
            print(f"❌ Error: '{audio_path}' is not a file")
            return 1
        
        print(f"🎵 Processing: {audio_path.name}")
        
        # Compare approaches if requested
        if args.compare:
            print("\n🔄 Comparing LLM vs Traditional ML approaches...")
            
            # LLM approach
            print("\n🤖 LLM Approach:")
            llm_result = classifier.predict(str(audio_path))
            print(f"  Transcription: {llm_result.get('transcription', 'N/A')}")
            print(f"  Predicted: {llm_result.get('predicted_digit', 'N/A')}")
            print(f"  Confidence: {llm_result.get('confidence', 'N/A')}")
            
            # Traditional ML approach
            print("\n📊 Traditional ML Approach:")
            try:
                from predict import predict_digit
                ml_result = predict_digit(str(audio_path))
                print(f"  Predicted: {ml_result}")
                print(f"  Confidence: N/A (traditional ML)")
            except ImportError:
                print("  Traditional ML not available (missing dependencies)")
            except Exception as e:
                print(f"  Error: {e}")
            
            # Save comparison results
            comparison = {
                "audio_file": str(audio_path),
                "llm_result": llm_result,
                "traditional_ml_result": ml_result if 'ml_result' in locals() else None
            }
            
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(comparison, f, indent=2, default=str)
                print(f"\n💾 Comparison results saved to {args.output}")
        
        else:
            # Single prediction
            result = classifier.predict(str(audio_path))
            
            if result.get('success', False):
                print(f"\n✅ Prediction successful!")
                print(f"📝 Transcription: {result['transcription']}")
                print(f"🔢 Predicted digit: {result['predicted_digit']}")
                print(f"🎯 Confidence: {result['confidence']}")
                
                if args.output:
                    with open(args.output, 'w') as f:
                        json.dump(result, f, indent=2, default=str)
                    print(f"\n💾 Results saved to {args.output}")
            else:
                print(f"\n❌ Prediction failed: {result.get('error', 'Unknown error')}")
                return 1
    
    return 0

if __name__ == "__main__":
    exit(main())

#!/usr/bin/env python3
"""
Train and evaluate LLM-based digit classifier on FSDD dataset.
This script demonstrates the LLM approach vs traditional ML.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Any
import logging
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from llm_model import LLMDigitClassifier, LocalWhisperClassifier
from dataset import load_fsdd_dataset

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('llm_training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def evaluate_llm_classifier(classifier, test_files: List[str], test_labels: List[int], logger) -> Dict[str, Any]:
    """
    Evaluate LLM classifier on test dataset.
    
    Args:
        classifier: LLM classifier instance
        test_files: List of test audio file paths
        test_labels: List of true labels
        logger: Logger instance
        
    Returns:
        Dictionary with evaluation results
    """
    logger.info(f"Starting evaluation on {len(test_files)} test files...")
    
    results = []
    correct_predictions = 0
    total_predictions = 0
    
    # Process files in batches to avoid overwhelming the API
    batch_size = 10
    for i in tqdm(range(0, len(test_files), batch_size), desc="Processing batches"):
        batch_files = test_files[i:i+batch_size]
        batch_labels = test_labels[i:i+batch_size]
        
        # Add small delay between batches to respect API rate limits
        if i > 0:
            time.sleep(1)
        
        for file_path, true_label in zip(batch_files, batch_labels):
            try:
                prediction = classifier.predict(file_path)
                
                if prediction["success"]:
                    predicted_digit = prediction["predicted_digit"]
                    is_correct = predicted_digit == str(true_label)
                    
                    if is_correct:
                        correct_predictions += 1
                    
                    results.append({
                        "file": file_path,
                        "true_label": true_label,
                        "predicted_digit": predicted_digit,
                        "transcription": prediction["transcription"],
                        "is_correct": is_correct,
                        "confidence": prediction["confidence"]
                    })
                    
                    total_predictions += 1
                    
                else:
                    logger.warning(f"Failed to process {file_path}: {prediction.get('error', 'Unknown error')}")
                    results.append({
                        "file": file_path,
                        "true_label": true_label,
                        "predicted_digit": "unknown",
                        "transcription": "",
                        "is_correct": False,
                        "confidence": "low",
                        "error": prediction.get('error', 'Unknown error')
                    })
                    
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                results.append({
                    "file": file_path,
                    "true_label": true_label,
                    "predicted_digit": "unknown",
                    "transcription": "",
                    "is_correct": False,
                    "confidence": "low",
                    "error": str(e)
                })
    
    # Calculate metrics
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
    
    # Per-digit accuracy
    digit_accuracy = {}
    for digit in range(10):
        digit_files = [r for r in results if r["true_label"] == digit]
        if digit_files:
            digit_correct = sum(1 for r in digit_files if r["is_correct"])
            digit_accuracy[digit] = digit_correct / len(digit_files)
    
    evaluation_results = {
        "overall_accuracy": accuracy,
        "total_predictions": total_predictions,
        "correct_predictions": correct_predictions,
        "digit_accuracy": digit_accuracy,
        "results": results
    }
    
    return evaluation_results

def save_results(results: Dict[str, Any], output_path: str):
    """Save evaluation results to JSON file."""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to {output_path}")

def print_summary(results: Dict[str, Any]):
    """Print evaluation summary."""
    print("\n" + "="*60)
    print("LLM DIGIT CLASSIFIER EVALUATION SUMMARY")
    print("="*60)
    print(f"Overall Accuracy: {results['overall_accuracy']:.3f} ({results['correct_predictions']}/{results['total_predictions']})")
    print(f"Total Predictions: {results['total_predictions']}")
    print(f"Correct Predictions: {results['correct_predictions']}")
    
    print("\nPer-Digit Accuracy:")
    for digit, acc in results['digit_accuracy'].items():
        print(f"  Digit {digit}: {acc:.3f}")
    
    print("\nSample Results:")
    for i, result in enumerate(results['results'][:5]):
        status = "✓" if result['is_correct'] else "✗"
        print(f"  {status} {result['file']}: True={result['true_label']}, Predicted={result['predicted_digit']}, Confidence={result['confidence']}")
    
    if len(results['results']) > 5:
        print(f"  ... and {len(results['results']) - 5} more results")

def main():
    """Main training and evaluation function."""
    logger = setup_logging()
    
    print("LLM Digit Classifier Training and Evaluation")
    print("=" * 50)
    
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY environment variable not set!")
        print("Please set your OpenAI API key:")
        print("  export OPENAI_API_KEY='your-api-key-here'  # Linux/Mac")
        print("  set OPENAI_API_KEY=your-api-key-here      # Windows")
        return
    
    print("✅ OpenAI API key found")
    
    # Load dataset
    print("\n📁 Loading FSDD dataset...")
    try:
        dataset = load_fsdd_dataset()
        print(f"✅ Dataset loaded: {len(dataset['files'])} audio files")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return
    
    # Split dataset (use smaller test set for API cost management)
    test_size = min(100, len(dataset['files']) // 5)  # Use 20% or max 100 files
    test_files = dataset['files'][:test_size]
    test_labels = dataset['labels'][:test_size]
    
    print(f"📊 Using {len(test_files)} files for evaluation (to manage API costs)")
    
    # Initialize LLM classifier
    print("\n🤖 Initializing LLM classifier...")
    try:
        classifier = LLMDigitClassifier(api_key=api_key)
        print("✅ LLM classifier initialized")
    except Exception as e:
        logger.error(f"Failed to initialize LLM classifier: {e}")
        return
    
    # Evaluate classifier
    print("\n🔍 Starting evaluation...")
    start_time = time.time()
    
    try:
        results = evaluate_llm_classifier(classifier, test_files, test_labels, logger)
        evaluation_time = time.time() - start_time
        
        results['evaluation_time_seconds'] = evaluation_time
        results['model_type'] = 'openai_whisper_gpt'
        
        print(f"✅ Evaluation completed in {evaluation_time:.2f} seconds")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return
    
    # Print and save results
    print_summary(results)
    
    # Save results
    output_path = "models/llm_evaluation_results.json"
    os.makedirs("models", exist_ok=True)
    save_results(results, output_path)
    
    print(f"\n💾 Results saved to {output_path}")
    print("\n🎯 LLM approach evaluation completed!")
    
    # Cost estimation
    estimated_cost = len(test_files) * 0.006  # Rough estimate: $0.006 per audio file
    print(f"💰 Estimated API cost: ~${estimated_cost:.3f}")

if __name__ == "__main__":
    main()

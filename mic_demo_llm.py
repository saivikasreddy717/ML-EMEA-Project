#!/usr/bin/env python3
"""
Live microphone demo using LLM-based digit classification.
Records audio and processes it in real-time using OpenAI Whisper + GPT.
"""

import os
import sys
import time
import tempfile
import wave
import numpy as np
from pathlib import Path
import threading
import queue
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

try:
    import sounddevice as sd
    import soundfile as sf
except ImportError:
    print("❌ Required packages not installed. Please install:")
    print("  pip install sounddevice soundfile")
    sys.exit(1)

from llm_model import LLMDigitClassifier, LocalWhisperClassifier

class LiveLLMDigitClassifier:
    """Real-time digit classification using microphone input."""
    
    def __init__(self, use_local: bool = False, api_key: str = None):
        """
        Initialize the live classifier.
        
        Args:
            use_local: Use local Whisper model instead of OpenAI API
            api_key: OpenAI API key (required if not using local mode)
        """
        self.use_local = use_local
        self.api_key = api_key
        
        # Audio settings
        self.sample_rate = 8000  # 8 kHz for compatibility with FSDD
        self.channels = 1
        self.dtype = np.int16
        
        # Initialize classifier
        try:
            if use_local:
                print("🤖 Initializing local Whisper classifier...")
                self.classifier = LocalWhisperClassifier()
                print("✅ Local classifier initialized")
            else:
                if not api_key:
                    api_key = os.getenv("OPENAI_API_KEY")
                    if not api_key:
                        raise ValueError("OpenAI API key required for non-local mode")
                
                print("🤖 Initializing OpenAI LLM classifier...")
                self.classifier = LLMDigitClassifier(api_key=api_key)
                print("✅ OpenAI classifier initialized")
        except Exception as e:
            print(f"❌ Error initializing classifier: {e}")
            raise
        
        # Audio processing
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.recording_thread = None
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def audio_callback(self, indata, frames, time, status):
        """Callback for audio input stream."""
        if status:
            self.logger.warning(f"Audio callback status: {status}")
        
        if self.is_recording:
            # Convert to int16 and add to queue
            audio_data = (indata * 32767).astype(np.int16)
            self.audio_queue.put(audio_data.copy())
    
    def start_recording(self):
        """Start recording audio from microphone."""
        self.is_recording = True
        self.audio_queue.queue.clear()  # Clear any old audio data
        
        print("🎤 Recording started... Speak a digit clearly!")
        print("   (Press Ctrl+C to stop)")
        
        # Start audio stream
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=np.float32,
            callback=self.audio_callback,
            blocksize=int(self.sample_rate * 0.5)  # 0.5 second blocks
        )
        self.stream.start()
    
    def stop_recording(self):
        """Stop recording and return collected audio data."""
        self.is_recording = False
        
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        
        # Collect all audio data from queue
        audio_chunks = []
        while not self.audio_queue.empty():
            try:
                chunk = self.audio_queue.get_nowait()
                audio_chunks.append(chunk)
            except queue.Empty:
                break
        
        if not audio_chunks:
            return None
        
        # Concatenate all chunks
        audio_data = np.concatenate(audio_chunks)
        return audio_data
    
    def save_audio_temp(self, audio_data: np.ndarray) -> str:
        """Save audio data to temporary WAV file."""
        if audio_data is None or len(audio_data) == 0:
            return None
        
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_path = temp_file.name
        temp_file.close()
        
        # Save as WAV
        with wave.open(temp_path, 'wb') as wav_file:
            wav_file.setnchannels(self.channels)
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(audio_data.tobytes())
        
        return temp_path
    
    def process_audio(self, audio_data: np.ndarray) -> dict:
        """Process audio data and return prediction results."""
        if audio_data is None or len(audio_data) == 0:
            return {
                "success": False,
                "error": "No audio data recorded",
                "transcription": "",
                "predicted_digit": "unknown"
            }
        
        # Check if audio has enough energy
        audio_energy = np.sqrt(np.mean(audio_data.astype(np.float32)**2))
        if audio_energy < 100:  # Threshold for silence
            return {
                "success": False,
                "error": "Audio too quiet - please speak louder",
                "transcription": "",
                "predicted_digit": "unknown"
            }
        
        # Save to temporary file
        temp_path = self.save_audio_temp(audio_data)
        if not temp_path:
            return {
                "success": False,
                "error": "Failed to save audio",
                "transcription": "",
                "predicted_digit": "unknown"
            }
        
        try:
            # Process with classifier
            result = self.classifier.predict(temp_path)
            
            # Clean up temporary file
            os.unlink(temp_path)
            
            return result
            
        except Exception as e:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            
            return {
                "success": False,
                "error": f"Processing error: {str(e)}",
                "transcription": "",
                "predicted_digit": "unknown"
            }
    
    def run_demo(self):
        """Run the live microphone demo."""
        print("🎯 Live LLM Digit Classifier Demo")
        print("=" * 40)
        print(f"Mode: {'Local Whisper' if self.use_local else 'OpenAI Whisper + GPT'}")
        print(f"Sample Rate: {self.sample_rate} Hz")
        print(f"Channels: {self.channels}")
        print("\nInstructions:")
        print("1. Speak a single digit (0-9) clearly")
        print("2. Wait for processing and prediction")
        print("3. Repeat or press Ctrl+C to exit")
        print("-" * 40)
        
        try:
            while True:
                input("\n🎤 Press Enter to record a digit (or Ctrl+C to exit)...")
                
                # Record audio
                self.start_recording()
                time.sleep(2)  # Record for 2 seconds
                audio_data = self.stop_recording()
                
                if audio_data is None:
                    print("❌ No audio recorded. Please try again.")
                    continue
                
                print("🔍 Processing audio...")
                
                # Process audio
                result = self.process_audio(audio_data)
                
                # Display results
                if result["success"]:
                    print(f"\n✅ Prediction successful!")
                    print(f"📝 Transcription: '{result['transcription']}'")
                    print(f"🔢 Predicted digit: {result['predicted_digit']}")
                    print(f"🎯 Confidence: {result['confidence']}")
                else:
                    print(f"\n❌ Prediction failed: {result.get('error', 'Unknown error')}")
                
                print("-" * 40)
                
        except KeyboardInterrupt:
            print("\n\n👋 Demo stopped by user")
        except Exception as e:
            print(f"\n❌ Error during demo: {e}")
        finally:
            if hasattr(self, 'stream'):
                self.stream.stop()
                self.stream.close()

def main():
    """Main function to run the demo."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Live microphone demo using LLM-based digit classification"
    )
    
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local Whisper model instead of OpenAI API"
    )
    
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (if not using --local)"
    )
    
    args = parser.parse_args()
    
    # Check dependencies
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError:
        print("❌ Required packages not installed. Please install:")
        print("  pip install sounddevice soundfile")
        return 1
    
    # Check for API key if not using local mode
    if not args.local:
        api_key = args.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ Error: OpenAI API key required for non-local mode")
            print("Please set OPENAI_API_KEY environment variable or use --local flag")
            return 1
    else:
        api_key = None
    
    try:
        # Initialize and run demo
        classifier = LiveLLMDigitClassifier(
            use_local=args.local,
            api_key=api_key
        )
        
        classifier.run_demo()
        
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())

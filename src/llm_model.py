import os
import openai
from typing import Optional, Dict, Any
import json
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class LLMDigitClassifier:
    """
    LLM-based digit classifier using OpenAI's Whisper for speech-to-text
    and GPT for digit classification.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the LLM digit classifier.
        
        Args:
            api_key: OpenAI API key. If None, will try to get from environment.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        openai.api_key = self.api_key
        self.client = openai.OpenAI(api_key=self.api_key)
        
        # System prompt for digit classification
        self.system_prompt = """You are a digit classification expert. Your task is to identify spoken digits from 0-9.

Given a transcription of someone speaking a digit, you must:
1. Identify the digit being spoken (0-9)
2. Return ONLY the digit number, nothing else
3. Be robust to various accents, speaking styles, and transcription errors
4. Handle cases where the transcription might be unclear or noisy

Examples:
- "zero" → 0
- "one" → 1
- "two" → 2
- "three" → 3
- "four" → 4
- "five" → 5
- "six" → 6
- "seven" → 7
- "eight" → 8
- "nine" → 9

If you cannot confidently identify a digit, return "unknown"."""
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def transcribe_audio(self, audio_file_path: str) -> str:
        """
        Transcribe audio file using OpenAI's Whisper model.
        
        Args:
            audio_file_path: Path to the audio file
            
        Returns:
            Transcribed text
        """
        try:
            with open(audio_file_path, "rb") as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    response_format="text"
                )
            return transcript.strip()
        except Exception as e:
            self.logger.error(f"Error transcribing audio: {e}")
            return ""
    
    def classify_digit(self, transcription: str) -> str:
        """
        Classify the transcribed text as a digit using GPT.
        
        Args:
            transcription: Transcribed text from audio
            
        Returns:
            Predicted digit (0-9) or "unknown"
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"Transcription: '{transcription}'\n\nWhat digit is being spoken?"}
                ],
                max_tokens=10,
                temperature=0.1
            )
            
            result = response.choices[0].message.content.strip()
            
            # Clean up the result to ensure it's just a digit
            if result.isdigit() and 0 <= int(result) <= 9:
                return result
            elif result.lower() in ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]:
                digit_map = {
                    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"
                }
                return digit_map[result.lower()]
            else:
                return "unknown"
                
        except Exception as e:
            self.logger.error(f"Error classifying digit: {e}")
            return "unknown"
    
    def predict(self, audio_file_path: str) -> Dict[str, Any]:
        """
        Complete prediction pipeline: transcribe audio and classify digit.
        
        Args:
            audio_file_path: Path to the audio file
            
        Returns:
            Dictionary with prediction results
        """
        self.logger.info(f"Processing audio file: {audio_file_path}")
        
        # Step 1: Transcribe audio
        transcription = self.transcribe_audio(audio_file_path)
        if not transcription:
            return {
                "success": False,
                "error": "Failed to transcribe audio",
                "transcription": "",
                "predicted_digit": "unknown"
            }
        
        self.logger.info(f"Transcription: '{transcription}'")
        
        # Step 2: Classify digit
        predicted_digit = self.classify_digit(transcription)
        
        self.logger.info(f"Predicted digit: {predicted_digit}")
        
        return {
            "success": True,
            "transcription": transcription,
            "predicted_digit": predicted_digit,
            "confidence": "high" if predicted_digit != "unknown" else "low"
        }
    
    def batch_predict(self, audio_files: list) -> list:
        """
        Process multiple audio files in batch.
        
        Args:
            audio_files: List of audio file paths
            
        Returns:
            List of prediction results
        """
        results = []
        for audio_file in audio_files:
            result = self.predict(audio_file)
            results.append({
                "file": audio_file,
                **result
            })
        return results


class LocalWhisperClassifier:
    """
    Alternative implementation using local Whisper model for offline processing.
    This requires more computational resources but doesn't need API calls.
    """
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize local Whisper classifier.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
        """
        try:
            import whisper
            self.model = whisper.load_model(model_size)
            self.logger = logging.getLogger(__name__)
        except ImportError:
            raise ImportError("Please install openai-whisper: pip install openai-whisper")
    
    def transcribe_audio(self, audio_file_path: str) -> str:
        """Transcribe audio using local Whisper model."""
        try:
            result = self.model.transcribe(audio_file_path)
            return result["text"].strip()
        except Exception as e:
            self.logger.error(f"Error transcribing audio: {e}")
            return ""
    
    def predict(self, audio_file_path: str) -> Dict[str, Any]:
        """Predict digit using local Whisper transcription."""
        transcription = self.transcribe_audio(audio_file_path)
        if not transcription:
            return {
                "success": False,
                "error": "Failed to transcribe audio",
                "transcription": "",
                "predicted_digit": "unknown"
            }
        
        # Simple rule-based classification for digits
        digit_keywords = {
            "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
            "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"
        }
        
        transcription_lower = transcription.lower()
        for keyword, digit in digit_keywords.items():
            if keyword in transcription_lower:
                return {
                    "success": True,
                    "transcription": transcription,
                    "predicted_digit": digit,
                    "confidence": "high"
                }
        
        return {
            "success": True,
            "transcription": transcription,
            "predicted_digit": "unknown",
            "confidence": "low"
        }

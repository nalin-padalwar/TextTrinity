from tasks.summarization import SummarizationTask
from tasks.generation import GenerationTask
from tasks.translation import TranslationTask
from tasks.sentiment import SentimentTask
from tasks.entity_extraction import EntityExtractionTask
from utils.config import Config
from utils.logger import ProcessingLogger

class NLPProcessor:
    """Main NLP processor that coordinates all tasks with intelligent fallbacks"""
    
    def __init__(self):
        self.config = Config()
        self.logger = ProcessingLogger()
        
        # Initialize task processors with shared logger
        self.summarization = SummarizationTask(self.config, self.logger)
        self.generation = GenerationTask(self.config, self.logger)
        self.translation = TranslationTask(self.config, self.logger)
        self.sentiment = SentimentTask(self.config, self.logger)
        self.entity_extraction = EntityExtractionTask(self.config, self.logger)
    
    def update_thresholds(self, thresholds):
        """Update confidence thresholds for all tasks"""
        self.config.update_thresholds(thresholds)
    
    def summarize(self, text):
        """Perform text summarization with fallback models"""
        return self.summarization.process(text)
    
    def generate(self, text):
        """Perform text generation with fallback models"""
        return self.generation.process(text)
    
    def translate(self, text, target_language):
        """Perform translation with fallback models"""
        return self.translation.process(text, target_language)
    
    def analyze_sentiment(self, text):
        """Perform sentiment analysis with fallback models"""
        return self.sentiment.process(text)
    
    def extract_entities(self, text):
        """Perform entity extraction with fallback models"""
        return self.entity_extraction.process(text)

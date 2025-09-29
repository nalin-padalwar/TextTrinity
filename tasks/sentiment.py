import random
import re
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import nltk

# Download required NLTK data
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

class SentimentTask:
    """Sentiment analysis with fallbacks: RoBERTa → DistilBERT → NLTK Sentiment"""
    
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.positive_words = self._load_positive_words()
        self.negative_words = self._load_negative_words()
        self.intensifiers = self._load_intensifiers()
    
    def process(self, text):
        """Process text with intelligent model fallbacks"""
        try:
            # Start with primary model (simulated RoBERTa)
            result = self._try_roberta_model(text)
            if result['success'] and result['confidence'] >= self.config.get_threshold('sentiment'):
                return result
            
            self.logger.log("sentiment", "WARNING", "RoBERTa confidence too low, trying DistilBERT fallback")
            
            # Fallback to DistilBERT (simulated)
            result = self._try_distilbert_model(text)
            if result['success'] and result['confidence'] >= self.config.get_threshold('sentiment') * 0.8:
                return result
            
            self.logger.log("sentiment", "WARNING", "DistilBERT confidence too low, using NLTK VADER fallback")
            
            # Final fallback to NLTK VADER
            return self._try_vader_model(text)
            
        except Exception as e:
            self.logger.log("sentiment", "ERROR", f"All models failed: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'confidence': 0.0,
                'model_used': 'none'
            }
    
    def _try_roberta_model(self, text):
        """Simulate RoBERTa model with sophisticated sentiment analysis"""
        try:
            # Analyze text for sentiment indicators
            sentiment_score, confidence = self._advanced_sentiment_analysis(text)
            
            # Convert to label and score format
            if sentiment_score > 0.1:
                label = "POSITIVE"
                score = (sentiment_score + 1) / 2  # Convert from [-1,1] to [0,1]
            elif sentiment_score < -0.1:
                label = "NEGATIVE"
                score = abs(sentiment_score)
            else:
                label = "NEUTRAL"
                score = 1 - abs(sentiment_score)
            
            self.logger.log("sentiment", "INFO", f"RoBERTa-like model confidence: {confidence:.3f}")
            
            return {
                'success': True,
                'output': {
                    'label': label,
                    'score': score
                },
                'confidence': confidence,
                'model_used': 'RoBERTa-like'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'confidence': 0.0,
                'model_used': 'RoBERTa-like'
            }
    
    def _try_distilbert_model(self, text):
        """Simulate DistilBERT model with good sentiment analysis"""
        try:
            # Use VADER as base but adjust for DistilBERT simulation
            vader_scores = self.vader_analyzer.polarity_scores(text)
            
            # Calculate sentiment
            if vader_scores['compound'] > 0.05:
                label = "POSITIVE"
                score = vader_scores['pos']
            elif vader_scores['compound'] < -0.05:
                label = "NEGATIVE"
                score = vader_scores['neg']
            else:
                label = "NEUTRAL"
                score = vader_scores['neu']
            
            # Adjust confidence for DistilBERT simulation
            confidence = min(0.9, 0.6 + abs(vader_scores['compound']) * 0.3)
            
            # Add some variation
            confidence += random.uniform(-0.05, 0.05)
            confidence = max(0.1, min(0.95, confidence))
            
            self.logger.log("sentiment", "INFO", f"DistilBERT-like model confidence: {confidence:.3f}")
            
            return {
                'success': True,
                'output': {
                    'label': label,
                    'score': score
                },
                'confidence': confidence,
                'model_used': 'DistilBERT-like'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'confidence': 0.0,
                'model_used': 'DistilBERT-like'
            }
    
    def _try_vader_model(self, text):
        """Use NLTK VADER for sentiment analysis"""
        try:
            scores = self.vader_analyzer.polarity_scores(text)
            
            # Determine label and score
            if scores['compound'] > 0.05:
                label = "POSITIVE"
                score = scores['pos']
            elif scores['compound'] < -0.05:
                label = "NEGATIVE"
                score = scores['neg']
            else:
                label = "NEUTRAL"
                score = scores['neu']
            
            # Calculate confidence based on compound score magnitude
            confidence = min(0.85, 0.5 + abs(scores['compound']) * 0.4)
            
            self.logger.log("sentiment", "INFO", f"VADER model confidence: {confidence:.3f}")
            
            return {
                'success': True,
                'output': {
                    'label': label,
                    'score': score
                },
                'confidence': confidence,
                'model_used': 'NLTK VADER'
            }
            
        except Exception as e:
            # Ultimate fallback - simple word counting
            return self._simple_sentiment_fallback(text)
    
    def _advanced_sentiment_analysis(self, text):
        """Advanced sentiment analysis combining multiple approaches"""
        # VADER baseline
        vader_scores = self.vader_analyzer.polarity_scores(text)
        vader_sentiment = vader_scores['compound']
        
        # Custom lexicon-based analysis
        lexicon_sentiment = self._lexicon_based_sentiment(text)
        
        # Pattern-based analysis
        pattern_sentiment = self._pattern_based_sentiment(text)
        
        # Combine scores with weights
        combined_sentiment = (
            0.5 * vader_sentiment +
            0.3 * lexicon_sentiment +
            0.2 * pattern_sentiment
        )
        
        # Calculate confidence based on agreement between methods
        agreement = 1 - abs(vader_sentiment - lexicon_sentiment) / 2
        confidence = min(0.95, 0.7 + agreement * 0.25)
        
        # Add some randomness to simulate model uncertainty
        confidence += random.uniform(-0.05, 0.05)
        confidence = max(0.1, min(0.95, confidence))
        
        return combined_sentiment, confidence
    
    def _lexicon_based_sentiment(self, text):
        """Simple lexicon-based sentiment analysis"""
        words = word_tokenize(text.lower())
        
        positive_count = sum(1 for word in words if word in self.positive_words)
        negative_count = sum(1 for word in words if word in self.negative_words)
        
        # Account for intensifiers
        intensified_positive = 0
        intensified_negative = 0
        
        for i, word in enumerate(words):
            if word in self.positive_words:
                if i > 0 and words[i-1] in self.intensifiers:
                    intensified_positive += 1
            elif word in self.negative_words:
                if i > 0 and words[i-1] in self.intensifiers:
                    intensified_negative += 1
        
        total_positive = positive_count + intensified_positive * 0.5
        total_negative = negative_count + intensified_negative * 0.5
        
        total_words = len(words)
        if total_words == 0:
            return 0
        
        sentiment_score = (total_positive - total_negative) / total_words
        return max(-1, min(1, sentiment_score * 5))  # Scale and bound
    
    def _pattern_based_sentiment(self, text):
        """Pattern-based sentiment analysis"""
        text_lower = text.lower()
        
        # Positive patterns
        positive_patterns = [
            r'\b(love|like|enjoy|amazing|wonderful|great|excellent|fantastic)\b',
            r'\b(good|nice|beautiful|awesome|perfect|brilliant)\b',
            r':\)|:-\)|:\]|:-\]',  # Emoticons
            r'\b(thank|thanks|grateful|appreciate)\b'
        ]
        
        # Negative patterns
        negative_patterns = [
            r'\b(hate|dislike|awful|terrible|horrible|bad|worst)\b',
            r'\b(sad|angry|frustrated|disappointed|upset)\b',
            r':\(|:-\(|:\[|:-\[',  # Negative emoticons
            r'\b(never|no|not|nothing|nobody)\b.*\b(good|like|love)\b'
        ]
        
        positive_matches = sum(len(re.findall(pattern, text_lower)) for pattern in positive_patterns)
        negative_matches = sum(len(re.findall(pattern, text_lower)) for pattern in negative_patterns)
        
        if positive_matches + negative_matches == 0:
            return 0
        
        return (positive_matches - negative_matches) / (positive_matches + negative_matches)
    
    def _simple_sentiment_fallback(self, text):
        """Simple word-counting fallback for sentiment analysis"""
        try:
            words = word_tokenize(text.lower())
            
            positive_count = sum(1 for word in words if word in self.positive_words)
            negative_count = sum(1 for word in words if word in self.negative_words)
            
            if positive_count > negative_count:
                label = "POSITIVE"
                score = min(0.8, positive_count / len(words) * 5)
            elif negative_count > positive_count:
                label = "NEGATIVE"
                score = min(0.8, negative_count / len(words) * 5)
            else:
                label = "NEUTRAL"
                score = 0.5
            
            confidence = 0.4  # Low confidence for simple fallback
            
            self.logger.log("sentiment", "INFO", "Using simple word-counting fallback")
            
            return {
                'success': True,
                'output': {
                    'label': label,
                    'score': score
                },
                'confidence': confidence,
                'model_used': 'Simple word counting'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'confidence': 0.0,
                'model_used': 'Simple fallback'
            }
    
    def _load_positive_words(self):
        """Load positive sentiment words"""
        return {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'awesome',
            'love', 'like', 'enjoy', 'beautiful', 'perfect', 'brilliant', 'outstanding',
            'superb', 'magnificent', 'marvelous', 'splendid', 'terrific', 'fabulous',
            'delightful', 'charming', 'pleasant', 'nice', 'fine', 'glad', 'happy',
            'joyful', 'cheerful', 'satisfied', 'pleased', 'content', 'thrilled',
            'excited', 'enthusiastic', 'optimistic', 'hopeful', 'confident', 'proud'
        }
    
    def _load_negative_words(self):
        """Load negative sentiment words"""
        return {
            'bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'dislike',
            'disgusting', 'revolting', 'repulsive', 'nasty', 'gross', 'ugly',
            'stupid', 'dumb', 'idiotic', 'foolish', 'ridiculous', 'absurd',
            'sad', 'depressed', 'miserable', 'unhappy', 'disappointed', 'frustrated',
            'angry', 'furious', 'annoyed', 'irritated', 'upset', 'worried',
            'concerned', 'anxious', 'nervous', 'scared', 'afraid', 'fearful',
            'devastating', 'shocking', 'disturbing', 'troubling', 'problematic'
        }
    
    def _load_intensifiers(self):
        """Load intensifier words that amplify sentiment"""
        return {
            'very', 'really', 'extremely', 'incredibly', 'absolutely', 'totally',
            'completely', 'utterly', 'quite', 'rather', 'fairly', 'pretty',
            'highly', 'deeply', 'truly', 'genuinely', 'seriously', 'definitely',
            'certainly', 'particularly', 'especially', 'remarkably', 'exceptionally'
        }

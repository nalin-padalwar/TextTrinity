import random
import re
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

class GenerationTask:
    """Text generation with fallbacks: GPT/T5 → Context-aware Generator → Templates"""
    
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.templates = self._load_templates()
    
    def process(self, text):
        """Process text with intelligent model fallbacks"""
        try:
            # Start with primary model (simulated GPT/T5)
            result = self._try_primary_model(text)
            if result['success'] and result['confidence'] >= self.config.get_threshold('generation'):
                return result
            
            self.logger.log("generation", "WARNING", "Primary model confidence too low, trying context-aware generator")
            
            # Fallback to context-aware generator
            result = self._try_context_aware_generator(text)
            if result['success'] and result['confidence'] >= self.config.get_threshold('generation') * 0.7:
                return result
            
            self.logger.log("generation", "WARNING", "Context-aware generator confidence too low, using template fallback")
            
            # Final fallback to templates
            return self._try_template_generator(text)
            
        except Exception as e:
            self.logger.log("generation", "ERROR", f"All models failed: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'confidence': 0.0,
                'model_used': 'none'
            }
    
    def _try_primary_model(self, text):
        """Simulate GPT/T5 model with intelligent text generation"""
        try:
            sentences = sent_tokenize(text)
            words = word_tokenize(text.lower())
            
            # Calculate complexity and coherence indicators
            avg_sentence_length = len(words) / len(sentences) if sentences else 0
            unique_words = len(set(words))
            
            # Generate continuation based on context
            generated_text = self._generate_contextual_continuation(text)
            
            # Calculate confidence based on text characteristics
            confidence = self._calculate_generation_confidence(text, generated_text, avg_sentence_length, unique_words)
            
            # Calculate perplexity estimate
            perplexity = self._estimate_perplexity(generated_text)
            
            self.logger.log("generation", "INFO", f"Primary model (GPT-like) confidence: {confidence:.3f}")
            
            return {
                'success': True,
                'output': generated_text,
                'confidence': confidence,
                'model_used': 'GPT-like',
                'perplexity': perplexity
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'confidence': 0.0,
                'model_used': 'GPT-like'
            }
    
    def _try_context_aware_generator(self, text):
        """Context-aware text generator using TF-IDF and n-grams"""
        try:
            sentences = sent_tokenize(text)
            words = word_tokenize(text.lower())
            
            # Extract key themes using TF-IDF
            key_terms = self._extract_key_terms(text)
            
            # Generate text based on context
            generated_text = self._generate_from_context(text, key_terms)
            
            # Calculate confidence
            confidence = min(0.8, 0.5 + (len(key_terms) * 0.05))
            perplexity = self._estimate_perplexity(generated_text)
            
            self.logger.log("generation", "INFO", f"Context-aware generator confidence: {confidence:.3f}")
            
            return {
                'success': True,
                'output': generated_text,
                'confidence': confidence,
                'model_used': 'Context-aware Generator',
                'perplexity': perplexity
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'confidence': 0.0,
                'model_used': 'Context-aware Generator'
            }
    
    def _try_template_generator(self, text):
        """Template-based text generator as final fallback"""
        try:
            # Analyze text to determine appropriate template
            template_type = self._determine_template_type(text)
            template = self.templates.get(template_type, self.templates['general'])
            
            # Extract key information for template filling
            key_info = self._extract_key_information(text)
            
            # Generate text using template
            generated_text = self._fill_template(template, key_info, text)
            
            confidence = 0.4  # Fixed confidence for template-based generation
            perplexity = 15.0  # Higher perplexity for template-based text
            
            self.logger.log("generation", "INFO", f"Template generator using {template_type} template")
            
            return {
                'success': True,
                'output': generated_text,
                'confidence': confidence,
                'model_used': f'Template ({template_type})',
                'perplexity': perplexity
            }
            
        except Exception as e:
            # Ultimate fallback
            fallback_text = f"Based on the provided text, here are some key observations: {text[:100]}..."
            
            return {
                'success': True,
                'output': fallback_text,
                'confidence': 0.2,
                'model_used': 'Simple fallback',
                'perplexity': 20.0
            }
    
    def _generate_contextual_continuation(self, text):
        """Generate contextual continuation of the text"""
        sentences = sent_tokenize(text)
        if not sentences:
            return "The provided text appears to discuss important concepts that merit further exploration."
        
        last_sentence = sentences[-1]
        words = word_tokenize(text.lower())
        
        # Extract key themes for better continuation
        key_words = [word for word in words if len(word) > 4 and word.isalpha()][:5]
        
        # Generate more sophisticated continuations based on content
        if any(word in words for word in ['technology', 'digital', 'computer', 'software']):
            continuation = f"The technological implications of these developments extend beyond current applications, potentially revolutionizing how we approach {key_words[0] if key_words else 'innovation'} in the future."
        elif any(word in words for word in ['health', 'medical', 'disease', 'treatment']):
            continuation = f"Medical professionals continue to explore new treatment approaches, with recent advances showing promising results in {key_words[0] if key_words else 'patient care'} and therapeutic outcomes."
        elif any(word in words for word in ['business', 'market', 'company', 'economic']):
            continuation = f"Market dynamics and economic factors play crucial roles in shaping business strategies, particularly in areas related to {key_words[0] if key_words else 'industry growth'} and competitive positioning."
        elif any(word in words for word in ['education', 'learning', 'student', 'school']):
            continuation = f"Educational institutions are adapting their methodologies to better serve students, with particular emphasis on {key_words[0] if key_words else 'learning outcomes'} and skill development."
        elif any(word in words for word in ['environment', 'climate', 'sustainable', 'green']):
            continuation = f"Environmental sustainability remains a critical focus, with innovative solutions emerging in {key_words[0] if key_words else 'conservation'} and ecological preservation efforts."
        elif any(word in words for word in ['research', 'study', 'analysis', 'investigation']):
            continuation = f"Ongoing research efforts continue to uncover new insights, particularly in understanding {key_words[0] if key_words else 'complex phenomena'} and their broader implications for society."
        elif any(word in words for word in ['problem', 'issue', 'challenge', 'difficulty']):
            continuation = f"Addressing these challenges requires innovative approaches and collaborative efforts, especially when dealing with {key_words[0] if key_words else 'complex issues'} that affect multiple stakeholders."
        else:
            continuation = f"This topic presents fascinating opportunities for exploration, particularly in understanding how {key_words[0] if key_words else 'various factors'} interact and influence broader outcomes."
        
        return f"{text.rstrip('.')}. {continuation}"
    
    def _extract_key_terms(self, text):
        """Extract key terms using TF-IDF"""
        try:
            sentences = sent_tokenize(text)
            if len(sentences) < 2:
                return word_tokenize(text.lower())[:5]
            
            vectorizer = TfidfVectorizer(max_features=10, stop_words='english', lowercase=True)
            tfidf_matrix = vectorizer.fit_transform(sentences)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            key_indices = np.argsort(mean_scores)[-5:]
            
            return [feature_names[i] for i in key_indices]
        except:
            return word_tokenize(text.lower())[:5]
    
    def _generate_from_context(self, text, key_terms):
        """Generate text based on extracted context"""
        sentences = sent_tokenize(text)
        
        # Create continuation based on key terms
        if key_terms:
            term_str = ', '.join(key_terms[:3])
            continuation = f"Building upon the concepts of {term_str}, we can explore how these elements interact and influence the broader context. "
            continuation += f"The relationship between these factors suggests that {key_terms[0] if key_terms else 'the main concept'} plays a central role in understanding the overall framework."
        else:
            continuation = "The analysis of this content reveals several interconnected themes that warrant deeper examination."
        
        return f"{text.rstrip('.')}. {continuation}"
    
    def _calculate_generation_confidence(self, original_text, generated_text, avg_sentence_length, unique_words):
        """Calculate confidence score for generated text"""
        base_confidence = 0.6
        
        # Adjust based on text characteristics
        if 10 <= avg_sentence_length <= 25:
            base_confidence += 0.1
        
        if unique_words > 20:
            base_confidence += 0.1
        
        # Check for coherence indicators
        if len(sent_tokenize(generated_text)) > 1:
            base_confidence += 0.05
        
        # Random variation to simulate model uncertainty
        variation = random.uniform(-0.1, 0.1)
        
        return min(0.95, max(0.3, base_confidence + variation))
    
    def _estimate_perplexity(self, text):
        """Estimate perplexity of generated text"""
        words = word_tokenize(text.lower())
        if len(words) < 5:
            return 20.0
        
        # Simple perplexity estimation based on word frequency and diversity
        unique_ratio = len(set(words)) / len(words)
        base_perplexity = 10.0
        
        # Lower perplexity for more diverse vocabulary
        estimated_perplexity = base_perplexity / max(0.1, unique_ratio)
        
        return min(50.0, max(5.0, estimated_perplexity))
    
    def _load_templates(self):
        """Load text generation templates"""
        return {
            'general': [
                "This analysis provides valuable insights into {topic}. The implications of these findings suggest {continuation}.",
                "Based on the presented information about {topic}, we can conclude that {continuation}.",
                "The discussion of {topic} highlights important considerations regarding {continuation}."
            ],
            'academic': [
                "The research on {topic} demonstrates significant findings that contribute to our understanding of {continuation}.",
                "This study of {topic} reveals critical insights with implications for {continuation}.",
                "The analysis presented regarding {topic} offers important perspectives on {continuation}."
            ],
            'narrative': [
                "The story of {topic} unfolds to reveal deeper meanings about {continuation}.",
                "Through the exploration of {topic}, we discover important truths about {continuation}.",
                "The narrative surrounding {topic} illustrates key themes related to {continuation}."
            ]
        }
    
    def _determine_template_type(self, text):
        """Determine appropriate template type based on text characteristics"""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['research', 'study', 'analysis', 'findings', 'methodology']):
            return 'academic'
        elif any(word in text_lower for word in ['story', 'character', 'plot', 'narrative', 'once']):
            return 'narrative'
        else:
            return 'general'
    
    def _extract_key_information(self, text):
        """Extract key information for template filling"""
        words = word_tokenize(text.lower())
        sentences = sent_tokenize(text)
        
        # Extract potential topics (nouns and important terms)
        important_words = [word for word in words if len(word) > 4 and word.isalpha()]
        topic = important_words[0] if important_words else "the subject"
        
        return {
            'topic': topic,
            'continuation': 'the broader implications and future considerations'
        }
    
    def _fill_template(self, templates, key_info, original_text):
        """Fill template with extracted information"""
        template = random.choice(templates)
        
        try:
            filled_template = template.format(**key_info)
        except:
            filled_template = f"Based on the analysis of {key_info.get('topic', 'the content')}, we can observe important patterns and insights."
        
        return f"{original_text.rstrip('.')}. {filled_template}"

import re
import numpy as np
from collections import Counter
from nltk.tokenize import word_tokenize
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

def calculate_rouge_score(reference_text, summary_text):
    """Calculate ROUGE-1 score for summarization evaluation"""
    try:
        # Tokenize and normalize
        reference_tokens = set(word_tokenize(reference_text.lower()))
        summary_tokens = set(word_tokenize(summary_text.lower()))
        
        if not reference_tokens:
            return 0.0
        
        # Calculate overlap
        overlap = len(reference_tokens.intersection(summary_tokens))
        
        # ROUGE-1 recall
        rouge_recall = overlap / len(reference_tokens)
        
        # ROUGE-1 precision
        if summary_tokens:
            rouge_precision = overlap / len(summary_tokens)
        else:
            rouge_precision = 0.0
        
        # ROUGE-1 F1 score
        if rouge_recall + rouge_precision > 0:
            rouge_f1 = 2 * (rouge_precision * rouge_recall) / (rouge_precision + rouge_recall)
        else:
            rouge_f1 = 0.0
        
        return rouge_f1
        
    except Exception:
        return 0.0

def calculate_bleu_score(reference_text, candidate_text):
    """Calculate BLEU score for translation evaluation"""
    try:
        # Simple BLEU-1 implementation
        reference_tokens = word_tokenize(reference_text.lower())
        candidate_tokens = word_tokenize(candidate_text.lower())
        
        if not reference_tokens or not candidate_tokens:
            return 0.0
        
        # Count n-gram matches (unigrams for simplicity)
        ref_counts = Counter(reference_tokens)
        cand_counts = Counter(candidate_tokens)
        
        # Calculate precision
        overlap = sum((cand_counts & ref_counts).values())
        precision = overlap / len(candidate_tokens) if candidate_tokens else 0
        
        # Brevity penalty
        bp = min(1.0, len(candidate_tokens) / len(reference_tokens))
        
        # BLEU score
        bleu = bp * precision
        
        return bleu
        
    except Exception:
        return 0.0

def calculate_f1_score(predicted_entities, true_entities):
    """Calculate F1 score for entity extraction evaluation"""
    try:
        if not predicted_entities and not true_entities:
            return 1.0
        
        if not predicted_entities or not true_entities:
            return 0.0
        
        # Convert to sets of (text, label) tuples for comparison
        pred_set = set((ent['text'].lower(), ent['label']) for ent in predicted_entities)
        true_set = set((ent['text'].lower(), ent['label']) for ent in true_entities)
        
        # Calculate precision, recall, and F1
        tp = len(pred_set.intersection(true_set))
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        return f1
        
    except Exception:
        return 0.0

def calculate_perplexity(text_tokens, model_probs=None):
    """Calculate or estimate perplexity for text generation evaluation"""
    try:
        if not text_tokens:
            return float('inf')
        
        if model_probs is None:
            # Estimate perplexity based on text characteristics
            unique_tokens = len(set(text_tokens))
            total_tokens = len(text_tokens)
            
            # Simple estimation: higher diversity = lower perplexity
            diversity_ratio = unique_tokens / total_tokens if total_tokens > 0 else 0
            
            # Base perplexity estimate
            base_perplexity = 15.0
            
            # Adjust based on diversity
            estimated_perplexity = base_perplexity / max(0.1, diversity_ratio)
            
            return min(100.0, max(1.0, estimated_perplexity))
        
        # Calculate actual perplexity if probabilities are provided
        log_prob_sum = sum(np.log(prob) for prob in model_probs if prob > 0)
        avg_log_prob = log_prob_sum / len(model_probs)
        perplexity = np.exp(-avg_log_prob)
        
        return perplexity
        
    except Exception:
        return 20.0  # Default moderate perplexity

def calculate_confidence_metrics(results):
    """Calculate confidence-based metrics across multiple tasks"""
    try:
        confidences = []
        successful_tasks = 0
        total_tasks = len(results)
        
        for task_name, result in results.items():
            if result.get('success', False):
                confidences.append(result.get('confidence', 0.0))
                successful_tasks += 1
        
        if not confidences:
            return {
                'avg_confidence': 0.0,
                'min_confidence': 0.0,
                'max_confidence': 0.0,
                'confidence_std': 0.0,
                'success_rate': 0.0
            }
        
        metrics = {
            'avg_confidence': np.mean(confidences),
            'min_confidence': np.min(confidences),
            'max_confidence': np.max(confidences),
            'confidence_std': np.std(confidences),
            'success_rate': successful_tasks / total_tasks
        }
        
        return metrics
        
    except Exception:
        return {
            'avg_confidence': 0.0,
            'min_confidence': 0.0,
            'max_confidence': 0.0,
            'confidence_std': 0.0,
            'success_rate': 0.0
        }

def evaluate_text_quality(text):
    """Evaluate general text quality metrics"""
    try:
        if not text or not text.strip():
            return {
                'readability': 0.0,
                'coherence': 0.0,
                'fluency': 0.0
            }
        
        # Basic readability (Flesch-like)
        sentences = re.split(r'[.!?]+', text)
        words = word_tokenize(text)
        
        if not sentences or not words:
            return {
                'readability': 0.0,
                'coherence': 0.0,
                'fluency': 0.0
            }
        
        avg_sentence_length = len(words) / len(sentences)
        avg_word_length = sum(len(word) for word in words) / len(words)
        
        # Simple readability score (0-100, higher is more readable)
        readability = max(0, min(100, 100 - (avg_sentence_length * 1.015) - (avg_word_length * 84.6)))
        
        # Coherence estimate based on repetition and structure
        unique_words = len(set(word.lower() for word in words))
        repetition_ratio = unique_words / len(words) if words else 0
        coherence = min(100, repetition_ratio * 100)
        
        # Fluency estimate based on sentence structure
        complete_sentences = sum(1 for s in sentences if len(s.strip()) > 0)
        fluency = min(100, (complete_sentences / len(sentences)) * 100) if sentences else 0
        
        return {
            'readability': readability / 100,  # Normalize to 0-1
            'coherence': coherence / 100,
            'fluency': fluency / 100
        }
        
    except Exception:
        return {
            'readability': 0.5,
            'coherence': 0.5,
            'fluency': 0.5
        }

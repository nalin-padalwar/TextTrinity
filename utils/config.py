class Config:
    """Configuration management for NLP processor"""
    
    def __init__(self):
        # Default confidence thresholds for each task
        self.thresholds = {
            'summarization': 0.7,
            'generation': 0.6,
            'translation': 0.8,
            'sentiment': 0.75,
            'entity': 0.7
        }
        
        # Model configurations
        self.model_configs = {
            'summarization': {
                'primary': 'pegasus',
                'fallbacks': ['t5', 'textrank'],
                'max_length': 150,
                'min_length': 50
            },
            'generation': {
                'primary': 'gpt',
                'fallbacks': ['context_aware', 'template'],
                'max_length': 200,
                'temperature': 0.7
            },
            'translation': {
                'primary': 'marian',
                'fallbacks': ['m2m100', 'rule_based'],
                'supported_languages': ['es', 'fr', 'de', 'it', 'pt', 'ru', 'zh', 'ja', 'ko', 'hi', 'ar']
            },
            'sentiment': {
                'primary': 'roberta',
                'fallbacks': ['distilbert', 'vader'],
                'labels': ['POSITIVE', 'NEGATIVE', 'NEUTRAL']
            },
            'entity': {
                'primary': 'spacy',
                'fallbacks': ['distilbert_ner', 'rule_based'],
                'entity_types': ['PERSON', 'ORG', 'GPE', 'DATE', 'TIME', 'MONEY', 'PERCENT']
            }
        }
        
        # Processing settings
        self.processing_settings = {
            'max_text_length': 10000,
            'min_text_length': 10,
            'batch_size': 32,
            'timeout_seconds': 30
        }
    
    def get_threshold(self, task_name):
        """Get confidence threshold for a specific task"""
        return self.thresholds.get(task_name, 0.5)
    
    def update_thresholds(self, new_thresholds):
        """Update confidence thresholds"""
        for task, threshold in new_thresholds.items():
            if task in self.thresholds:
                self.thresholds[task] = threshold
    
    def get_model_config(self, task_name):
        """Get model configuration for a specific task"""
        return self.model_configs.get(task_name, {})
    
    def get_processing_setting(self, setting_name):
        """Get processing setting value"""
        return self.processing_settings.get(setting_name)
    
    def is_text_valid(self, text):
        """Validate input text"""
        if not text or not isinstance(text, str):
            return False, "Text must be a non-empty string"
        
        text_length = len(text.strip())
        min_length = self.get_processing_setting('min_text_length')
        max_length = self.get_processing_setting('max_text_length')
        
        if text_length < min_length:
            return False, f"Text too short (minimum {min_length} characters)"
        
        if text_length > max_length:
            return False, f"Text too long (maximum {max_length} characters)"
        
        return True, "Text is valid"
    
    def get_fallback_sequence(self, task_name):
        """Get the fallback sequence for a task"""
        config = self.get_model_config(task_name)
        sequence = [config.get('primary', 'unknown')]
        sequence.extend(config.get('fallbacks', []))
        return sequence
    
    def is_language_supported(self, language_code):
        """Check if language is supported for translation"""
        supported = self.model_configs['translation']['supported_languages']
        return language_code in supported
    
    def get_supported_languages(self):
        """Get list of supported translation languages"""
        return self.model_configs['translation']['supported_languages'].copy()
    
    def get_entity_types(self):
        """Get supported entity types"""
        return self.model_configs['entity']['entity_types'].copy()
    
    def get_sentiment_labels(self):
        """Get supported sentiment labels"""
        return self.model_configs['sentiment']['labels'].copy()
    
    def update_model_config(self, task_name, config_updates):
        """Update model configuration for a task"""
        if task_name in self.model_configs:
            self.model_configs[task_name].update(config_updates)
    
    def reset_to_defaults(self):
        """Reset all configurations to default values"""
        self.__init__()
    
    def export_config(self):
        """Export current configuration as dictionary"""
        return {
            'thresholds': self.thresholds.copy(),
            'model_configs': self.model_configs.copy(),
            'processing_settings': self.processing_settings.copy()
        }
    
    def import_config(self, config_dict):
        """Import configuration from dictionary"""
        if 'thresholds' in config_dict:
            self.thresholds.update(config_dict['thresholds'])
        
        if 'model_configs' in config_dict:
            for task, config in config_dict['model_configs'].items():
                if task in self.model_configs:
                    self.model_configs[task].update(config)
        
        if 'processing_settings' in config_dict:
            self.processing_settings.update(config_dict['processing_settings'])

import datetime
import json

class ProcessingLogger:
    """Logger for NLP processing decisions and fallbacks"""
    
    def __init__(self):
        self.logs = []
        self.session_start = datetime.datetime.now()
    
    def log(self, task, level, message, details=None):
        """Log a processing event"""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        
        log_entry = {
            'timestamp': timestamp,
            'task': task,
            'level': level,
            'message': message,
            'details': details or {}
        }
        
        self.logs.append(log_entry)
        
        # Also print to console for debugging
        print(f"[{timestamp}] {level} - {task}: {message}")
    
    def log_model_decision(self, task, model_used, confidence, success, reason=None):
        """Log model selection decision"""
        details = {
            'model_used': model_used,
            'confidence': confidence,
            'success': success,
            'reason': reason
        }
        
        if success:
            message = f"Using {model_used} with confidence {confidence:.3f}"
            level = "INFO"
        else:
            message = f"Failed to use {model_used}: {reason}"
            level = "ERROR"
        
        self.log(task, level, message, details)
    
    def log_fallback_event(self, task, from_model, to_model, reason):
        """Log fallback event"""
        message = f"Falling back from {from_model} to {to_model}: {reason}"
        details = {
            'from_model': from_model,
            'to_model': to_model,
            'reason': reason
        }
        
        self.log(task, "WARNING", message, details)
    
    def log_performance_metric(self, task, metric_name, value):
        """Log performance metrics"""
        message = f"{metric_name}: {value}"
        details = {
            'metric_name': metric_name,
            'value': value
        }
        
        self.log(task, "INFO", message, details)
    
    def log_error(self, task, error_message, error_type=None):
        """Log error events"""
        details = {
            'error_type': error_type,
            'error_message': error_message
        }
        
        self.log(task, "ERROR", error_message, details)
    
    def get_logs(self, task=None, level=None):
        """Retrieve logs with optional filtering"""
        filtered_logs = self.logs
        
        if task:
            filtered_logs = [log for log in filtered_logs if log['task'] == task]
        
        if level:
            filtered_logs = [log for log in filtered_logs if log['level'] == level]
        
        return filtered_logs
    
    def get_logs_by_timeframe(self, start_time=None, end_time=None):
        """Get logs within a specific timeframe"""
        # For simplicity, return all logs if no time filtering is specified
        # In a real implementation, you would parse timestamps and filter
        return self.logs
    
    def clear_logs(self):
        """Clear all logs"""
        self.logs = []
        self.session_start = datetime.datetime.now()
    
    def get_summary_stats(self):
        """Get summary statistics of logged events"""
        total_logs = len(self.logs)
        
        if total_logs == 0:
            return {
                'total_logs': 0,
                'by_level': {},
                'by_task': {},
                'session_duration': 0
            }
        
        # Count by level
        by_level = {}
        for log in self.logs:
            level = log['level']
            by_level[level] = by_level.get(level, 0) + 1
        
        # Count by task
        by_task = {}
        for log in self.logs:
            task = log['task']
            by_task[task] = by_task.get(task, 0) + 1
        
        # Calculate session duration
        session_duration = (datetime.datetime.now() - self.session_start).total_seconds()
        
        return {
            'total_logs': total_logs,
            'by_level': by_level,
            'by_task': by_task,
            'session_duration': session_duration
        }
    
    def export_logs(self, format='json'):
        """Export logs in specified format"""
        if format == 'json':
            return json.dumps(self.logs, indent=2, default=str)
        elif format == 'csv':
            # Simple CSV export
            if not self.logs:
                return "timestamp,task,level,message\n"
            
            csv_lines = ["timestamp,task,level,message"]
            for log in self.logs:
                line = f"{log['timestamp']},{log['task']},{log['level']},\"{log['message']}\""
                csv_lines.append(line)
            
            return "\n".join(csv_lines)
        else:
            return str(self.logs)
    
    def get_model_usage_stats(self):
        """Get statistics about model usage across tasks"""
        model_usage = {}
        
        for log in self.logs:
            details = log.get('details', {})
            model_used = details.get('model_used')
            
            if model_used:
                task = log['task']
                if task not in model_usage:
                    model_usage[task] = {}
                
                if model_used not in model_usage[task]:
                    model_usage[task][model_used] = 0
                
                model_usage[task][model_used] += 1
        
        return model_usage
    
    def get_fallback_frequency(self):
        """Get frequency of fallback events by task"""
        fallback_counts = {}
        
        for log in self.logs:
            if log['level'] == 'WARNING' and 'fallback' in log['message'].lower():
                task = log['task']
                fallback_counts[task] = fallback_counts.get(task, 0) + 1
        
        return fallback_counts
    
    def get_confidence_distribution(self):
        """Get distribution of confidence scores across tasks"""
        confidence_data = {}
        
        for log in self.logs:
            details = log.get('details', {})
            confidence = details.get('confidence')
            
            if confidence is not None:
                task = log['task']
                if task not in confidence_data:
                    confidence_data[task] = []
                
                confidence_data[task].append(confidence)
        
        return confidence_data

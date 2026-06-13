#!/usr/bin/env python3
"""
Personalized ML Analysis Module
Uses user's current readings + historical data for better predictions
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import json
import sys
import warnings
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

class PersonalizedHealthMLAnalyzer:
    def __init__(self):
        self.sensor_anomaly_detector = None
        self.respiratory_classifier = None
        self.personal_baseline_detector = None
        self.scaler = StandardScaler()
        self.setup_models()
    
    def setup_models(self):
        """Initialize ML models"""
        # 1. Sensor Anomaly Detection
        self.sensor_anomaly_detector = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_estimators=100
        )
        
        # 2. Respiratory Disease Classification
        self.respiratory_classifier = RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            max_depth=12
        )
        
        # 3. Personal Baseline Anomaly Detection
        self.personal_baseline_detector = IsolationForest(
            contamination=0.15,  # More sensitive for personal baselines
            random_state=42,
            n_estimators=50
        )
        
        # Train with general medical patterns
        self.train_general_models()
    
    def train_general_models(self):
        """Train models with general medical patterns"""
        # Generate general training data (same as before but more compact)
        normal_data, anomaly_data, respiratory_data, respiratory_labels = self.generate_training_data()
        
        # Train sensor anomaly detector
        self.sensor_anomaly_detector.fit(normal_data)
        
        # Train respiratory classifier
        respiratory_data_scaled = self.scaler.fit_transform(respiratory_data)
        self.respiratory_classifier.fit(respiratory_data_scaled, respiratory_labels)
    
    def generate_training_data(self):
        """Generate compact training data"""
        np.random.seed(42)
        
        # Normal sensor data (1000 samples)
        normal_data = []
        for _ in range(1000):
            age = np.random.randint(18, 80)
            hr_mean = 75 if age < 60 else 70
            normal_data.append([
                max(50, np.random.normal(hr_mean, 10)),
                max(95, min(100, np.random.normal(98, 1.5))),
                max(70, np.random.normal(95, 15)),
                max(12, np.random.normal(16, 2)),
                np.random.normal(98.6, 0.8)
            ])
        
        # Anomaly data (100 samples)
        anomaly_data = []
        for _ in range(100):
            anomaly_type = np.random.choice(['zero', 'extreme', 'negative'])
            if anomaly_type == 'zero':
                anomaly_data.append([0, 0, 0, 0, 0])
            elif anomaly_type == 'extreme':
                anomaly_data.append([300, 110, 500, 50, 120])
            else:
                anomaly_data.append([-50, -30, -100, -10, -20])
        
        # Respiratory disease data (400 samples)
        respiratory_data = []
        respiratory_labels = []
        
        conditions = [
            {'name': 'Normal', 'hr': (70, 8), 'spo2': (98, 1.5), 'rr': (16, 2), 'temp': (98.6, 0.8)},
            {'name': 'Asthma', 'hr': (90, 12), 'spo2': (93, 3), 'rr': (25, 4), 'temp': (98.6, 0.8)},
            {'name': 'COPD', 'hr': (85, 15), 'spo2': (90, 4), 'rr': (22, 3), 'temp': (98.6, 0.8)},
            {'name': 'Pneumonia', 'hr': (105, 15), 'spo2': (91, 3), 'rr': (28, 5), 'temp': (101.5, 1.5)}
        ]
        
        for label, condition in enumerate(conditions):
            for _ in range(100):
                respiratory_data.append([
                    np.random.normal(*condition['hr']),
                    np.random.normal(*condition['spo2']),
                    np.random.normal(*condition['rr']),
                    np.random.normal(*condition['temp'])
                ])
                respiratory_labels.append(label)
        
        return (np.array(normal_data), np.array(anomaly_data), 
                np.array(respiratory_data), np.array(respiratory_labels))
    
    def calculate_personal_baseline(self, user_history):
        """Calculate user's personal baseline from their history"""
        if len(user_history) < 3:
            return None
        
        # Convert history to DataFrame for easier analysis
        df = pd.DataFrame(user_history)
        
        # Calculate personal normal ranges
        baseline = {
            'heart_rate': {
                'mean': df['heart_rate'].mean(),
                'std': df['heart_rate'].std(),
                'min': df['heart_rate'].quantile(0.1),
                'max': df['heart_rate'].quantile(0.9)
            },
            'spo2': {
                'mean': df['spo2'].mean(),
                'std': df['spo2'].std(),
                'min': df['spo2'].quantile(0.1),
                'max': df['spo2'].quantile(0.9)
            },
            'blood_glucose': {
                'mean': df['blood_glucose'].mean(),
                'std': df['blood_glucose'].std(),
                'min': df['blood_glucose'].quantile(0.1),
                'max': df['blood_glucose'].quantile(0.9)
            },
            'respiration_rate': {
                'mean': df['respiration_rate'].mean(),
                'std': df['respiration_rate'].std(),
                'min': df['respiration_rate'].quantile(0.1),
                'max': df['respiration_rate'].quantile(0.9)
            },
            'temperature': {
                'mean': df.get('temperature', pd.Series([98.6])).mean(),
                'std': df.get('temperature', pd.Series([98.6])).std(),
                'min': df.get('temperature', pd.Series([98.6])).quantile(0.1),
                'max': df.get('temperature', pd.Series([98.6])).quantile(0.9)
            }
        }
        
        # Train personal anomaly detector if enough data
        if len(user_history) >= 5:
            personal_data = []
            for reading in user_history:
                personal_data.append([
                    reading.get('heart_rate', 75),
                    reading.get('spo2', 98),
                    reading.get('blood_glucose', 95),
                    reading.get('respiration_rate', 16),
                    reading.get('temperature', 98.6)
                ])
            
            try:
                self.personal_baseline_detector.fit(np.array(personal_data))
                baseline['has_personal_model'] = True
            except:
                baseline['has_personal_model'] = False
        else:
            baseline['has_personal_model'] = False
        
        return baseline
    
    def analyze_trend_patterns(self, user_history):
        """Analyze trends in user's historical data"""
        if len(user_history) < 5:
            return {'trend_analysis': 'Insufficient data for trend analysis'}
        
        # Sort by timestamp
        history_sorted = sorted(user_history, key=lambda x: x.get('timestamp', ''))
        
        # Get recent vs older readings
        recent_count = min(3, len(history_sorted) // 2)
        recent_readings = history_sorted[-recent_count:]
        older_readings = history_sorted[:-recent_count] if len(history_sorted) > recent_count else history_sorted[:-1]
        
        trends = {}
        
        for vital in ['heart_rate', 'spo2', 'blood_glucose', 'respiration_rate']:
            if recent_readings and older_readings:
                recent_avg = np.mean([r.get(vital, 0) for r in recent_readings])
                older_avg = np.mean([r.get(vital, 0) for r in older_readings])
                
                change = recent_avg - older_avg
                change_percent = (change / older_avg * 100) if older_avg != 0 else 0
                
                if abs(change_percent) > 10:
                    direction = 'increasing' if change > 0 else 'decreasing'
                    trends[vital] = {
                        'direction': direction,
                        'change_percent': round(change_percent, 1),
                        'significance': 'high' if abs(change_percent) > 20 else 'moderate'
                    }
                else:
                    trends[vital] = {'direction': 'stable', 'change_percent': round(change_percent, 1)}
        
        return {'trend_analysis': trends}
    
    def detect_personal_anomaly(self, current_reading, personal_baseline):
        """Detect if current reading is anomalous for this specific user"""
        if not personal_baseline:
            return {'personal_anomaly': False, 'reason': 'No personal baseline available'}
        
        anomalies = []
        
        # Check each vital against personal baseline
        vitals = ['heart_rate', 'spo2', 'blood_glucose', 'respiration_rate', 'temperature']
        
        for vital in vitals:
            current_value = current_reading.get(vital, 0)
            baseline = personal_baseline.get(vital, {})
            
            if baseline:
                mean = baseline.get('mean', 0)
                std = baseline.get('std', 0)
                
                # Check if value is more than 2 standard deviations from personal mean
                if std > 0:
                    z_score = abs(current_value - mean) / std
                    if z_score > 2:
                        anomalies.append({
                            'vital': vital,
                            'current': current_value,
                            'personal_mean': round(mean, 1),
                            'z_score': round(z_score, 2),
                            'severity': 'high' if z_score > 3 else 'moderate'
                        })
        
        # Use personal model if available
        personal_model_result = None
        if personal_baseline.get('has_personal_model'):
            try:
                reading_array = np.array([[
                    current_reading.get('heart_rate', 75),
                    current_reading.get('spo2', 98),
                    current_reading.get('blood_glucose', 95),
                    current_reading.get('respiration_rate', 16),
                    current_reading.get('temperature', 98.6)
                ]])
                
                prediction = self.personal_baseline_detector.predict(reading_array)[0]
                personal_model_result = prediction == -1
            except:
                personal_model_result = None
        
        return {
            'personal_anomaly': len(anomalies) > 0 or personal_model_result,
            'anomalies': anomalies,
            'personal_model_detected': personal_model_result,
            'total_anomalies': len(anomalies)
        }
    
    def comprehensive_personalized_analysis(self, current_reading, user_history):
        """Perform comprehensive analysis using current reading + user history"""
        
        # 1. Calculate personal baseline
        personal_baseline = self.calculate_personal_baseline(user_history)
        
        # 2. Analyze trends
        trend_analysis = self.analyze_trend_patterns(user_history)
        
        # 3. General sensor anomaly detection
        sensor_analysis = self.detect_sensor_anomaly(current_reading)
        
        # 4. Personal anomaly detection
        personal_anomaly = self.detect_personal_anomaly(current_reading, personal_baseline)
        
        # 5. Respiratory disease prediction (enhanced with personal context)
        respiratory_analysis = self.predict_respiratory_condition_enhanced(current_reading, personal_baseline)
        
        # 6. Generate personalized recommendations
        recommendations = self.generate_personalized_recommendations(
            current_reading, sensor_analysis, personal_anomaly, respiratory_analysis, trend_analysis, len(user_history)
        )
        
        return {
            'current_reading': current_reading,
            'personal_baseline': personal_baseline,
            'trend_analysis': trend_analysis,
            'sensor_analysis': sensor_analysis,
            'personal_anomaly': personal_anomaly,
            'respiratory_analysis': respiratory_analysis,
            'recommendations': recommendations,
            'data_quality': {
                'history_count': len(user_history),
                'has_personal_baseline': personal_baseline is not None,
                'trend_analysis_available': len(user_history) >= 5
            }
        }
    
    def detect_sensor_anomaly(self, reading):
        """Standard sensor anomaly detection"""
        try:
            data = np.array([[
                reading.get('heart_rate', 0),
                reading.get('spo2', 0),
                reading.get('blood_glucose', 0),
                reading.get('respiration_rate', 0),
                reading.get('temperature', 98.6)
            ]])
            
            prediction = self.sensor_anomaly_detector.predict(data)[0]
            anomaly_score = self.sensor_anomaly_detector.decision_function(data)[0]
            
            return {
                'is_anomaly': prediction == -1,
                'confidence': abs(float(anomaly_score)),
                'severity': 'high' if abs(anomaly_score) > 0.5 else 'medium' if abs(anomaly_score) > 0.2 else 'low'
            }
        except Exception as e:
            return {'error': str(e)}
    
    def predict_respiratory_condition_enhanced(self, reading, personal_baseline):
        """Enhanced respiratory prediction using personal context"""
        try:
            # Standard prediction
            data = np.array([[
                reading.get('heart_rate', 75),
                reading.get('spo2', 98),
                reading.get('respiration_rate', 16),
                reading.get('temperature', 98.6)
            ]])
            
            data_scaled = self.scaler.transform(data)
            prediction = self.respiratory_classifier.predict(data_scaled)[0]
            probabilities = self.respiratory_classifier.predict_proba(data_scaled)[0]
            
            conditions = ['Normal', 'Asthma', 'COPD', 'Pneumonia']
            condition = conditions[prediction]
            confidence = float(max(probabilities))
            
            # Adjust confidence based on personal baseline
            personal_context = "No personal baseline available"
            if personal_baseline:
                # Check if current reading deviates significantly from personal normal
                hr_deviation = abs(reading.get('heart_rate', 75) - personal_baseline['heart_rate']['mean'])
                spo2_deviation = abs(reading.get('spo2', 98) - personal_baseline['spo2']['mean'])
                
                if hr_deviation > personal_baseline['heart_rate']['std'] * 2 or spo2_deviation > personal_baseline['spo2']['std'] * 2:
                    confidence *= 1.1  # Increase confidence if significantly different from personal normal
                    personal_context = f"Significantly different from your personal baseline"
                else:
                    personal_context = f"Within your typical range"
            
            confidence = min(confidence, 1.0)  # Cap at 100%
            
            return {
                'predicted_condition': condition,
                'confidence': confidence,
                'probabilities': {conditions[i]: float(probabilities[i]) for i in range(len(conditions))},
                'personal_context': personal_context,
                'risk_level': 'high' if confidence > 0.8 else 'medium' if confidence > 0.6 else 'low'
            }
        except Exception as e:
            return {'error': str(e)}
    
    def generate_personalized_recommendations(self, reading, sensor_analysis, personal_anomaly, respiratory_analysis, trend_analysis, history_count):
        """Generate personalized recommendations based on all analysis"""
        recommendations = []
        
        # Sensor issues
        if sensor_analysis.get('is_anomaly'):
            recommendations.append({
                'type': 'sensor_warning',
                'priority': 'high',
                'message': 'Sensor readings appear abnormal. Please check sensor connections and recalibrate.',
                'icon': 'fa-exclamation-triangle'
            })
        
        # Personal anomalies
        if personal_anomaly.get('personal_anomaly'):
            anomaly_count = personal_anomaly.get('total_anomalies', 0)
            if anomaly_count > 0:
                recommendations.append({
                    'type': 'personal_alert',
                    'priority': 'medium',
                    'message': f'Your readings are unusual compared to your personal baseline ({anomaly_count} vitals affected).',
                    'icon': 'fa-user-md'
                })
        
        # Respiratory conditions
        condition = respiratory_analysis.get('predicted_condition', 'Normal')
        if condition != 'Normal':
            condition_messages = {
                'Asthma': 'Asthma pattern detected. Monitor for triggers and ensure rescue inhaler availability.',
                'COPD': 'COPD pattern detected. Consider consulting pulmonologist for ongoing management.',
                'Pneumonia': 'Pneumonia pattern detected. Seek immediate medical attention if symptoms persist.'
            }
            
            recommendations.append({
                'type': 'medical_alert',
                'priority': 'high' if condition == 'Pneumonia' else 'medium',
                'message': condition_messages.get(condition, 'Consult healthcare provider.'),
                'condition': condition,
                'icon': 'fa-stethoscope'
            })
        
        # Trend-based recommendations
        trends = trend_analysis.get('trend_analysis', {})
        if isinstance(trends, dict):
            for vital, trend_info in trends.items():
                if isinstance(trend_info, dict) and trend_info.get('significance') == 'high':
                    recommendations.append({
                        'type': 'trend_alert',
                        'priority': 'medium',
                        'message': f'Your {vital.replace("_", " ")} has been {trend_info["direction"]} by {abs(trend_info["change_percent"])}% recently.',
                        'icon': 'fa-chart-line'
                    })
        
        # Data quality recommendations
        if history_count < 5:
            recommendations.append({
                'type': 'data_quality',
                'priority': 'low',
                'message': f'Take more readings to improve analysis accuracy. You have {history_count} readings, recommended: 10+.',
                'icon': 'fa-database'
            })
        
        # General health advice
        if not recommendations or all(r['type'] in ['data_quality'] for r in recommendations):
            recommendations.append({
                'type': 'general_health',
                'priority': 'low',
                'message': 'Your readings look good! Continue maintaining healthy habits.',
                'icon': 'fa-heart'
            })
        
        return recommendations

def main():
    """Main function for command line usage"""
    if len(sys.argv) != 3:
        print(json.dumps({'error': 'Usage: python ml_analysis_personalized.py <current_reading_json> <user_history_json>'}))
        return
    
    try:
        current_reading = json.loads(sys.argv[1])
        user_history = json.loads(sys.argv[2])
        
        analyzer = PersonalizedHealthMLAnalyzer()
        results = analyzer.comprehensive_personalized_analysis(current_reading, user_history)
        
        print(json.dumps(results, indent=2))
    except Exception as e:
        print(json.dumps({'error': str(e)}))

if __name__ == '__main__':
    main()
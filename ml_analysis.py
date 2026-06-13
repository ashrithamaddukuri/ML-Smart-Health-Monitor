#!/usr/bin/env python3
"""
ML Analysis Module for Health Monitor
Detects sensor abnormalities and respiratory diseases
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import json
import sys
import warnings
warnings.filterwarnings('ignore')

class HealthMLAnalyzer:
    def __init__(self):
        self.sensor_anomaly_detector = None
        self.respiratory_classifier = None
        self.scaler = StandardScaler()
        self.setup_models()
    
    def setup_models(self):
        """Initialize and train ML models"""
        # 1. Sensor Anomaly Detection Model (Isolation Forest)
        self.sensor_anomaly_detector = IsolationForest(
            contamination=0.1,  # 10% expected anomalies
            random_state=42,
            n_estimators=100
        )
        
        # 2. Respiratory Disease Classification Model
        self.respiratory_classifier = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )
        
        # Train models with synthetic data (in production, use real datasets)
        self.train_models()
    
    def generate_training_data(self):
        """Generate synthetic training data for demonstration"""
        np.random.seed(42)
        
        # Normal sensor readings
        normal_data = []
        for _ in range(1000):
            normal_data.append([
                np.random.normal(75, 10),    # heart_rate (60-100 normal)
                np.random.normal(97, 2),     # spo2 (95-100 normal)
                np.random.normal(100, 20),   # blood_glucose (70-140 normal)
                np.random.normal(16, 3),     # respiration_rate (12-20 normal)
                np.random.normal(98.6, 1)    # temperature (97-99 normal)
            ])
        
        # Anomalous sensor readings (sensor malfunctions)
        anomaly_data = []
        for _ in range(100):
            anomaly_data.append([
                np.random.choice([0, 300, -10]),  # Clearly wrong values
                np.random.choice([0, 110, 50]),
                np.random.choice([0, 500, -50]),
                np.random.choice([0, 50, -5]),
                np.random.choice([0, 120, 50])
            ])
        
        sensor_data = np.array(normal_data + anomaly_data)
        sensor_labels = np.array([1]*1000 + [-1]*100)  # 1=normal, -1=anomaly
        
        # Respiratory disease training data
        respiratory_data = []
        respiratory_labels = []
        
        # Normal respiratory patterns
        for _ in range(300):
            respiratory_data.append([
                np.random.normal(75, 8),     # heart_rate
                np.random.normal(98, 1.5),   # spo2
                np.random.normal(16, 2),     # respiration_rate
                np.random.normal(98.6, 0.8)  # temperature
            ])
            respiratory_labels.append(0)  # Normal
        
        # Asthma patterns (higher RR, lower SpO2 during episodes)
        for _ in range(100):
            respiratory_data.append([
                np.random.normal(85, 10),    # elevated heart rate
                np.random.normal(94, 3),     # lower spo2
                np.random.normal(24, 4),     # elevated respiration rate
                np.random.normal(98.6, 0.8)
            ])
            respiratory_labels.append(1)  # Asthma
        
        # COPD patterns (consistently low SpO2, elevated RR)
        for _ in range(100):
            respiratory_data.append([
                np.random.normal(80, 12),
                np.random.normal(91, 4),     # consistently low spo2
                np.random.normal(22, 3),     # elevated respiration rate
                np.random.normal(98.6, 0.8)
            ])
            respiratory_labels.append(2)  # COPD
        
        # Pneumonia patterns (fever, elevated RR, low SpO2)
        for _ in range(100):
            respiratory_data.append([
                np.random.normal(95, 15),    # elevated heart rate
                np.random.normal(92, 3),     # low spo2
                np.random.normal(26, 4),     # high respiration rate
                np.random.normal(101, 2)     # fever
            ])
            respiratory_labels.append(3)  # Pneumonia
        
        return (sensor_data, sensor_labels, 
                np.array(respiratory_data), np.array(respiratory_labels))
    
    def train_models(self):
        """Train the ML models"""
        sensor_data, sensor_labels, respiratory_data, respiratory_labels = self.generate_training_data()
        
        # Train sensor anomaly detector
        normal_sensor_data = sensor_data[sensor_labels == 1]
        self.sensor_anomaly_detector.fit(normal_sensor_data)
        
        # Train respiratory classifier
        self.scaler.fit(respiratory_data)
        respiratory_data_scaled = self.scaler.transform(respiratory_data)
        self.respiratory_classifier.fit(respiratory_data_scaled, respiratory_labels)
    
    def detect_sensor_anomaly(self, readings):
        """Detect if sensor readings are anomalous"""
        try:
            data = np.array([[
                readings['heart_rate'],
                readings['spo2'],
                readings['blood_glucose'],
                readings['respiration_rate'],
                readings.get('temperature', 98.6)
            ]])
            
            # Predict anomaly (-1 = anomaly, 1 = normal)
            prediction = self.sensor_anomaly_detector.predict(data)[0]
            anomaly_score = self.sensor_anomaly_detector.decision_function(data)[0]
            
            is_anomaly = prediction == -1
            confidence = abs(anomaly_score)
            
            return {
                'is_anomaly': bool(is_anomaly),
                'confidence': float(confidence),
                'severity': 'high' if confidence > 0.5 else 'medium' if confidence > 0.2 else 'low'
            }
        except Exception as e:
            return {'error': str(e)}
    
    def predict_respiratory_condition(self, readings):
        """Predict respiratory conditions"""
        try:
            data = np.array([[
                readings['heart_rate'],
                readings['spo2'],
                readings['respiration_rate'],
                readings.get('temperature', 98.6)
            ]])
            
            data_scaled = self.scaler.transform(data)
            prediction = self.respiratory_classifier.predict(data_scaled)[0]
            probabilities = self.respiratory_classifier.predict_proba(data_scaled)[0]
            
            conditions = ['Normal', 'Asthma', 'COPD', 'Pneumonia']
            condition = conditions[prediction]
            confidence = float(max(probabilities))
            
            # Get all probabilities
            condition_probabilities = {
                conditions[i]: float(probabilities[i]) 
                for i in range(len(conditions))
            }
            
            return {
                'predicted_condition': condition,
                'confidence': confidence,
                'probabilities': condition_probabilities,
                'risk_level': 'high' if confidence > 0.8 else 'medium' if confidence > 0.6 else 'low'
            }
        except Exception as e:
            return {'error': str(e)}
    
    def comprehensive_analysis(self, readings):
        """Perform comprehensive ML analysis"""
        results = {
            'sensor_analysis': self.detect_sensor_anomaly(readings),
            'respiratory_analysis': self.predict_respiratory_condition(readings),
            'recommendations': []
        }
        
        # Generate recommendations based on analysis
        if results['sensor_analysis'].get('is_anomaly'):
            results['recommendations'].append({
                'type': 'sensor_warning',
                'message': 'Sensor readings appear abnormal. Please check sensor connections and recalibrate if necessary.',
                'priority': 'high'
            })
        
        respiratory_condition = results['respiratory_analysis'].get('predicted_condition', 'Normal')
        if respiratory_condition != 'Normal':
            condition_recommendations = {
                'Asthma': 'Consider consulting a pulmonologist. Monitor for triggers and ensure rescue inhaler availability.',
                'COPD': 'Chronic condition detected. Regular monitoring and pulmonologist consultation recommended.',
                'Pneumonia': 'Potential infection detected. Seek immediate medical attention if symptoms persist.'
            }
            
            results['recommendations'].append({
                'type': 'medical_alert',
                'condition': respiratory_condition,
                'message': condition_recommendations.get(respiratory_condition, 'Consult healthcare provider.'),
                'priority': 'high' if respiratory_condition == 'Pneumonia' else 'medium'
            })
        
        return results

def main():
    """Main function for command line usage"""
    if len(sys.argv) != 2:
        print(json.dumps({'error': 'Usage: python ml_analysis.py <json_readings>'}))
        return
    
    try:
        readings = json.loads(sys.argv[1])
        analyzer = HealthMLAnalyzer()
        results = analyzer.comprehensive_analysis(readings)
        print(json.dumps(results, indent=2))
    except Exception as e:
        print(json.dumps({'error': str(e)}))

if __name__ == '__main__':
    main()
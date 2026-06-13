#!/usr/bin/env python3
"""
Predictive ML Analysis Module for Analysis Page
Includes sensor anomaly detection, respiratory disease prediction, and future risk assessment
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import json
import sys
import warnings
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

class PredictiveHealthMLAnalyzer:
    def __init__(self):
        self.sensor_anomaly_detector = None
        self.respiratory_classifier = None
        self.personal_baseline_detector = None
        self.trend_predictor = None
        self.risk_predictor = None
        self.scaler = StandardScaler()
        self.trend_scaler = StandardScaler()
        self.setup_models()
    
    def setup_models(self):
        """Initialize all ML models"""
        # 1. Sensor Anomaly Detection
        self.sensor_anomaly_detector = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_estimators=150
        )
        
        # 2. Respiratory Disease Classification
        self.respiratory_classifier = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            max_depth=15
        )
        
        # 3. Personal Baseline Anomaly Detection
        self.personal_baseline_detector = IsolationForest(
            contamination=0.15,
            random_state=42,
            n_estimators=100
        )
        
        # 4. Trend Prediction (for future vital signs)
        self.trend_predictor = GradientBoostingRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=6
        )
        
        # 5. Risk Prediction (for future respiratory disease risk)
        self.risk_predictor = RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            max_depth=12
        )
        
        # Train general models
        self.train_general_models()
    
    def train_general_models(self):
        """Train models with medical patterns"""
        # Generate training data
        normal_data, anomaly_data, respiratory_data, respiratory_labels = self.generate_comprehensive_training_data()
        
        # Train sensor anomaly detector
        self.sensor_anomaly_detector.fit(normal_data)
        
        # Train respiratory classifier
        respiratory_data_scaled = self.scaler.fit_transform(respiratory_data)
        self.respiratory_classifier.fit(respiratory_data_scaled, respiratory_labels)
        
        # Train trend and risk predictors with time series data
        self.train_predictive_models()
    
    def generate_comprehensive_training_data(self):
        """Generate comprehensive training data including time series"""
        np.random.seed(42)
        
        # Normal sensor data (1500 samples)
        normal_data = []
        for _ in range(1500):
            age = np.random.randint(18, 80)
            hr_mean = 75 if age < 60 else 70
            normal_data.append([
                max(50, np.random.normal(hr_mean, 10)),
                max(95, min(100, np.random.normal(98, 1.5))),
                max(70, np.random.normal(95, 15)),
                max(12, np.random.normal(16, 2)),
                np.random.normal(98.6, 0.8)
            ])
        
        # Anomaly data (150 samples)
        anomaly_data = []
        for _ in range(150):
            anomaly_type = np.random.choice(['zero', 'extreme', 'negative', 'drift'])
            if anomaly_type == 'zero':
                anomaly_data.append([0, 0, 0, 0, 0])
            elif anomaly_type == 'extreme':
                anomaly_data.append([300, 110, 500, 50, 120])
            elif anomaly_type == 'negative':
                anomaly_data.append([-50, -30, -100, -10, -20])
            else:  # drift
                anomaly_data.append([200, 105, 400, 40, 110])
        
        # Enhanced respiratory disease data (800 samples)
        respiratory_data = []
        respiratory_labels = []
        
        conditions = [
            # Normal, Asthma, COPD, Pneumonia, Early Risk
            {'name': 'Normal', 'hr': (72, 8), 'spo2': (98, 1.5), 'rr': (16, 2), 'temp': (98.6, 0.8)},
            {'name': 'Asthma', 'hr': (88, 12), 'spo2': (93, 3), 'rr': (24, 4), 'temp': (98.6, 0.8)},
            {'name': 'COPD', 'hr': (82, 15), 'spo2': (89, 4), 'rr': (22, 3), 'temp': (98.6, 0.8)},
            {'name': 'Pneumonia', 'hr': (105, 15), 'spo2': (90, 3), 'rr': (28, 5), 'temp': (101.5, 1.5)},
            {'name': 'Early_Risk', 'hr': (78, 10), 'spo2': (96, 2), 'rr': (18, 3), 'temp': (98.8, 1.0)}
        ]
        
        for label, condition in enumerate(conditions):
            samples = 200 if label < 4 else 160  # More samples for early risk detection
            for _ in range(samples):
                respiratory_data.append([
                    np.random.normal(*condition['hr']),
                    np.random.normal(*condition['spo2']),
                    np.random.normal(*condition['rr']),
                    np.random.normal(*condition['temp'])
                ])
                respiratory_labels.append(label)
        
        return (np.array(normal_data), np.array(anomaly_data), 
                np.array(respiratory_data), np.array(respiratory_labels))
    
    def train_predictive_models(self):
        """Train predictive models for trend and risk analysis"""
        # Generate time series data for trend prediction
        time_series_data = []
        time_series_targets = []
        
        # Simulate user health trajectories
        for user_id in range(100):  # 100 simulated users
            # Generate a health trajectory for each user
            base_hr = np.random.normal(75, 10)
            base_spo2 = np.random.normal(98, 2)
            base_rr = np.random.normal(16, 3)
            
            # Simulate health decline or improvement over time
            trend_hr = np.random.normal(0, 0.5)  # HR trend per reading
            trend_spo2 = np.random.normal(0, 0.2)  # SpO2 trend per reading
            trend_rr = np.random.normal(0, 0.3)  # RR trend per reading
            
            user_readings = []
            for reading_num in range(10):  # 10 readings per user
                current_hr = base_hr + (trend_hr * reading_num) + np.random.normal(0, 2)
                current_spo2 = base_spo2 + (trend_spo2 * reading_num) + np.random.normal(0, 0.5)
                current_rr = base_rr + (trend_rr * reading_num) + np.random.normal(0, 1)
                
                user_readings.append([current_hr, current_spo2, current_rr])
                
                # If we have at least 3 readings, predict the next one
                if len(user_readings) >= 3:
                    # Use last 3 readings to predict next
                    features = np.array(user_readings[-3:]).flatten()  # Flatten last 3 readings
                    target = [current_hr, current_spo2, current_rr]  # Current reading as target
                    
                    time_series_data.append(features)
                    time_series_targets.append(target)
        
        # Train trend predictor if we have enough data
        if len(time_series_data) > 50:
            X_trend = np.array(time_series_data)
            y_trend = np.array(time_series_targets)
            
            # Train separate predictors for each vital sign
            self.hr_predictor = GradientBoostingRegressor(n_estimators=100, random_state=42)
            self.spo2_predictor = GradientBoostingRegressor(n_estimators=100, random_state=42)
            self.rr_predictor = GradientBoostingRegressor(n_estimators=100, random_state=42)
            
            self.hr_predictor.fit(X_trend, y_trend[:, 0])  # HR
            self.spo2_predictor.fit(X_trend, y_trend[:, 1])  # SpO2
            self.rr_predictor.fit(X_trend, y_trend[:, 2])  # RR
    
    def calculate_personal_baseline(self, user_history):
        """Calculate user's personal baseline with enhanced statistics"""
        if len(user_history) < 3:
            return None
        
        df = pd.DataFrame(user_history)
        
        # Enhanced baseline calculation
        baseline = {}
        vitals = ['heart_rate', 'spo2', 'blood_glucose', 'respiration_rate', 'temperature']
        
        for vital in vitals:
            if vital in df.columns:
                values = df[vital].dropna()
                if len(values) > 0:
                    baseline[vital] = {
                        'mean': float(values.mean()),
                        'std': float(values.std()),
                        'min': float(values.quantile(0.1)),
                        'max': float(values.quantile(0.9)),
                        'median': float(values.median()),
                        'trend': self.calculate_vital_trend(values),
                        'stability': float(values.std() / values.mean()) if values.mean() != 0 else 0
                    }
        
        # Train personal anomaly detector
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
    
    def calculate_vital_trend(self, values):
        """Calculate trend direction for a vital sign"""
        if len(values) < 3:
            return 'insufficient_data'
        
        # Simple linear regression to detect trend
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if abs(slope) < 0.1:
            return 'stable'
        elif slope > 0:
            return 'increasing'
        else:
            return 'decreasing'
    
    def predict_future_vitals(self, user_history):
        """Predict future vital signs based on user's trend"""
        if len(user_history) < 5:
            return None
        
        try:
            # Get last 3 readings for prediction
            recent_readings = user_history[-3:]
            features = []
            
            for reading in recent_readings:
                features.extend([
                    reading.get('heart_rate', 75),
                    reading.get('spo2', 98),
                    reading.get('respiration_rate', 16)
                ])
            
            features = np.array(features).reshape(1, -1)
            
            # Predict next reading
            predicted_hr = self.hr_predictor.predict(features)[0]
            predicted_spo2 = self.spo2_predictor.predict(features)[0]
            predicted_rr = self.rr_predictor.predict(features)[0]
            
            return {
                'predicted_heart_rate': float(predicted_hr),
                'predicted_spo2': float(predicted_spo2),
                'predicted_respiration_rate': float(predicted_rr),
                'confidence': 0.75,  # Base confidence
                'prediction_horizon': '1-2 readings ahead'
            }
        except:
            return None
    
    def assess_future_respiratory_risk(self, user_history, current_reading):
        """Assess risk of developing respiratory diseases in the future"""
        if len(user_history) < 5:
            return {
                'risk_assessment': 'insufficient_data',
                'message': 'Need more historical data for risk assessment'
            }
        
        # Analyze trends in respiratory-related vitals
        df = pd.DataFrame(user_history + [current_reading])
        
        risk_factors = {}
        risk_score = 0
        
        # 1. SpO2 declining trend
        if 'spo2' in df.columns:
            spo2_trend = self.calculate_vital_trend(df['spo2'])
            if spo2_trend == 'decreasing':
                risk_factors['declining_oxygen'] = {
                    'severity': 'moderate',
                    'description': 'Oxygen saturation showing declining trend'
                }
                risk_score += 2
        
        # 2. Respiration rate increasing trend
        if 'respiration_rate' in df.columns:
            rr_trend = self.calculate_vital_trend(df['respiration_rate'])
            if rr_trend == 'increasing':
                risk_factors['increasing_breathing_rate'] = {
                    'severity': 'moderate',
                    'description': 'Breathing rate showing increasing trend'
                }
                risk_score += 2
        
        # 3. Heart rate compensation pattern
        if 'heart_rate' in df.columns and 'spo2' in df.columns:
            hr_spo2_correlation = df['heart_rate'].corr(df['spo2'])
            if hr_spo2_correlation < -0.5:  # Negative correlation suggests compensation
                risk_factors['compensatory_tachycardia'] = {
                    'severity': 'high',
                    'description': 'Heart rate increasing as oxygen decreases (compensation pattern)'
                }
                risk_score += 3
        
        # 4. Variability in vital signs (instability)
        for vital in ['heart_rate', 'spo2', 'respiration_rate']:
            if vital in df.columns:
                stability = df[vital].std() / df[vital].mean() if df[vital].mean() != 0 else 0
                if stability > 0.15:  # High variability
                    risk_factors[f'{vital}_instability'] = {
                        'severity': 'low',
                        'description': f'{vital.replace("_", " ").title()} showing high variability'
                    }
                    risk_score += 1
        
        # Calculate overall risk level
        if risk_score >= 6:
            risk_level = 'high'
            risk_message = 'Multiple concerning trends detected. Consider preventive consultation with pulmonologist.'
        elif risk_score >= 3:
            risk_level = 'moderate'
            risk_message = 'Some concerning patterns detected. Monitor closely and consider medical consultation.'
        elif risk_score >= 1:
            risk_level = 'low'
            risk_message = 'Minor concerns detected. Continue regular monitoring.'
        else:
            risk_level = 'minimal'
            risk_message = 'No significant risk factors detected. Maintain healthy habits.'
        
        return {
            'risk_level': risk_level,
            'risk_score': risk_score,
            'risk_factors': risk_factors,
            'message': risk_message,
            'recommendation': self.get_risk_recommendations(risk_level, risk_factors)
        }
    
    def get_risk_recommendations(self, risk_level, risk_factors):
        """Generate recommendations based on risk assessment"""
        recommendations = []
        
        if risk_level == 'high':
            recommendations.extend([
                'Schedule consultation with pulmonologist within 1-2 weeks',
                'Monitor vital signs daily',
                'Avoid known respiratory irritants',
                'Consider pulmonary function tests'
            ])
        elif risk_level == 'moderate':
            recommendations.extend([
                'Schedule routine check-up with primary care physician',
                'Monitor vital signs 2-3 times per week',
                'Practice breathing exercises',
                'Maintain good air quality at home'
            ])
        elif risk_level == 'low':
            recommendations.extend([
                'Continue regular health monitoring',
                'Practice good respiratory hygiene',
                'Stay physically active within comfort limits'
            ])
        
        # Specific recommendations based on risk factors
        if 'declining_oxygen' in risk_factors:
            recommendations.append('Pay special attention to activities that may affect breathing')
        
        if 'compensatory_tachycardia' in risk_factors:
            recommendations.append('Monitor for symptoms like shortness of breath or fatigue')
        
        return recommendations
    
    def comprehensive_analysis_with_prediction(self, current_reading, user_history):
        """Perform comprehensive analysis including predictions"""
        
        # 1. Personal baseline calculation
        personal_baseline = self.calculate_personal_baseline(user_history)
        
        # 2. Current reading analysis
        sensor_analysis = self.detect_sensor_anomaly(current_reading)
        personal_anomaly = self.detect_personal_anomaly(current_reading, personal_baseline)
        respiratory_analysis = self.predict_respiratory_condition(current_reading, personal_baseline)
        
        # 3. Predictive analysis
        future_vitals = self.predict_future_vitals(user_history)
        future_risk = self.assess_future_respiratory_risk(user_history, current_reading)
        
        # 4. Trend analysis
        trend_analysis = self.analyze_comprehensive_trends(user_history)
        
        # 5. Generate comprehensive recommendations
        recommendations = self.generate_comprehensive_recommendations(
            current_reading, sensor_analysis, personal_anomaly, respiratory_analysis,
            future_vitals, future_risk, trend_analysis, len(user_history)
        )
        
        return {
            'current_analysis': {
                'sensor_analysis': sensor_analysis,
                'personal_anomaly': personal_anomaly,
                'respiratory_analysis': respiratory_analysis
            },
            'personal_baseline': personal_baseline,
            'predictive_analysis': {
                'future_vitals': future_vitals,
                'future_risk': future_risk
            },
            'trend_analysis': trend_analysis,
            'recommendations': recommendations,
            'data_quality': {
                'history_count': len(user_history),
                'has_personal_baseline': personal_baseline is not None,
                'predictive_analysis_available': len(user_history) >= 5,
                'risk_assessment_available': len(user_history) >= 5
            }
        }
    
    def detect_sensor_anomaly(self, reading):
        """Detect sensor anomalies"""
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
                'is_anomaly': bool(prediction == -1),
                'confidence': float(abs(anomaly_score)),
                'severity': 'high' if abs(anomaly_score) > 0.5 else 'medium' if abs(anomaly_score) > 0.2 else 'low'
            }
        except Exception as e:
            return {'error': str(e)}
    
    def detect_personal_anomaly(self, reading, personal_baseline):
        """Detect personal anomalies"""
        if not personal_baseline:
            return {'personal_anomaly': False, 'reason': 'No personal baseline available'}
        
        anomalies = []
        vitals = ['heart_rate', 'spo2', 'blood_glucose', 'respiration_rate', 'temperature']
        
        for vital in vitals:
            current_value = reading.get(vital, 0)
            baseline = personal_baseline.get(vital, {})
            
            if baseline and 'mean' in baseline and 'std' in baseline:
                mean = baseline['mean']
                std = baseline['std']
                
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
        
        return {
            'personal_anomaly': len(anomalies) > 0,
            'anomalies': anomalies,
            'total_anomalies': len(anomalies)
        }
    
    def predict_respiratory_condition(self, reading, personal_baseline):
        """Predict respiratory condition with personal context"""
        try:
            data = np.array([[
                reading.get('heart_rate', 75),
                reading.get('spo2', 98),
                reading.get('respiration_rate', 16),
                reading.get('temperature', 98.6)
            ]])
            
            data_scaled = self.scaler.transform(data)
            prediction = self.respiratory_classifier.predict(data_scaled)[0]
            probabilities = self.respiratory_classifier.predict_proba(data_scaled)[0]
            
            conditions = ['Normal', 'Asthma', 'COPD', 'Pneumonia', 'Early_Risk']
            condition = conditions[prediction]
            confidence = float(max(probabilities))
            
            # Personal context
            personal_context = "No personal baseline available"
            if personal_baseline:
                deviations = []
                for vital in ['heart_rate', 'spo2', 'respiration_rate']:
                    if vital in personal_baseline:
                        current = reading.get(vital, 0)
                        mean = personal_baseline[vital]['mean']
                        std = personal_baseline[vital]['std']
                        if std > 0:
                            z_score = abs(current - mean) / std
                            if z_score > 2:
                                deviations.append(vital)
                
                if deviations:
                    personal_context = f"Significantly different from your baseline in: {', '.join(deviations)}"
                else:
                    personal_context = "Within your typical range"
            
            return {
                'predicted_condition': condition,
                'confidence': confidence,
                'probabilities': {conditions[i]: float(probabilities[i]) for i in range(len(conditions))},
                'personal_context': personal_context,
                'risk_level': 'high' if confidence > 0.8 else 'medium' if confidence > 0.6 else 'low'
            }
        except Exception as e:
            return {'error': str(e)}
    
    def analyze_comprehensive_trends(self, user_history):
        """Analyze comprehensive trends in user data"""
        if len(user_history) < 5:
            return {'trend_analysis': 'Insufficient data for trend analysis'}
        
        df = pd.DataFrame(user_history)
        trends = {}
        
        vitals = ['heart_rate', 'spo2', 'blood_glucose', 'respiration_rate', 'temperature']
        
        for vital in vitals:
            if vital in df.columns:
                values = df[vital].dropna()
                if len(values) >= 3:
                    trend_direction = self.calculate_vital_trend(values)
                    
                    # Calculate rate of change
                    if len(values) >= 2:
                        recent_avg = values.tail(3).mean() if len(values) >= 3 else values.iloc[-1]
                        older_avg = values.head(len(values)//2).mean()
                        change_percent = ((recent_avg - older_avg) / older_avg * 100) if older_avg != 0 else 0
                        
                        trends[vital] = {
                            'direction': trend_direction,
                            'change_percent': round(change_percent, 1),
                            'significance': 'high' if abs(change_percent) > 15 else 'moderate' if abs(change_percent) > 5 else 'low',
                            'stability': round(values.std() / values.mean(), 3) if values.mean() != 0 else 0
                        }
        
        return {'trend_analysis': trends}
    
    def generate_comprehensive_recommendations(self, reading, sensor_analysis, personal_anomaly, 
                                            respiratory_analysis, future_vitals, future_risk, 
                                            trend_analysis, history_count):
        """Generate comprehensive recommendations"""
        recommendations = []
        
        # Sensor issues
        if sensor_analysis.get('is_anomaly'):
            recommendations.append({
                'type': 'sensor_warning',
                'priority': 'high',
                'message': 'Sensor readings appear abnormal. Check connections and recalibrate.',
                'icon': 'fa-exclamation-triangle'
            })
        
        # Personal anomalies
        if personal_anomaly.get('personal_anomaly'):
            recommendations.append({
                'type': 'personal_alert',
                'priority': 'medium',
                'message': f'Your readings are unusual compared to your baseline ({personal_anomaly.get("total_anomalies", 0)} vitals affected).',
                'icon': 'fa-user-md'
            })
        
        # Respiratory conditions
        condition = respiratory_analysis.get('predicted_condition', 'Normal')
        if condition != 'Normal':
            priority = 'high' if condition in ['Pneumonia'] else 'medium'
            recommendations.append({
                'type': 'medical_alert',
                'priority': priority,
                'message': f'{condition} pattern detected. Consider medical consultation.',
                'icon': 'fa-stethoscope'
            })
        
        # Future risk recommendations
        if future_risk and future_risk.get('risk_level') in ['moderate', 'high']:
            recommendations.append({
                'type': 'future_risk',
                'priority': 'medium' if future_risk['risk_level'] == 'moderate' else 'high',
                'message': f'Future respiratory risk: {future_risk["risk_level"]}. {future_risk["message"]}',
                'icon': 'fa-exclamation-circle'
            })
        
        # Predictive recommendations
        if future_vitals:
            recommendations.append({
                'type': 'predictive_insight',
                'priority': 'low',
                'message': f'Based on trends, next reading may show HR: {future_vitals["predicted_heart_rate"]:.0f}, SpO2: {future_vitals["predicted_spo2"]:.0f}%',
                'icon': 'fa-crystal-ball'
            })
        
        return recommendations

def main():
    """Main function for command line usage"""
    if len(sys.argv) != 3:
        print(json.dumps({'error': 'Usage: python ml_analysis_predictive.py <current_reading_json> <user_history_json>'}))
        return
    
    try:
        current_reading = json.loads(sys.argv[1])
        user_history = json.loads(sys.argv[2])
        
        analyzer = PredictiveHealthMLAnalyzer()
        results = analyzer.comprehensive_analysis_with_prediction(current_reading, user_history)
        
        print(json.dumps(results, indent=2))
    except Exception as e:
        print(json.dumps({'error': str(e)}))

if __name__ == '__main__':
    main()
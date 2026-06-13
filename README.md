# IoT Health Monitoring System

A real-time health monitoring web application that integrates with IoT sensors via **ThingSpeak** to track vital signs, classify health conditions, and provide AI-powered analysis with personalized insights.

---

## Features

- **Real-time IoT Data** from ThingSpeak sensors (Heart Rate, SpO₂, Blood Glucose, Respiration Rate, Temperature)
- **Health Classification** — Normal, Mild, Critical with specialist recommendations
- **AI-Powered ML Analysis** — Sensor anomaly detection + Respiratory disease prediction
- **Personalized Baseline** — Compares readings to user's own historical data
- **Future Risk Prediction** — Predicts potential respiratory risks based on trends
- **Email Alerts** — Notifies guardian via Gmail when critical readings are detected
- **User Authentication** — OTP-based email verification with secure login
- **Health History** — Stores and displays past readings with trend analysis
- **Doctor Recommendations** — Location-based specialist finder via Google Maps

---

## Project Structure

```
├── frontend/
│   ├── index.html          # Login & Registration page
│   ├── dashboard.html      # Main health monitoring dashboard
│   ├── analysis.html       # AI-powered trend & ML analysis
│   ├── pastdata.html       # Health history page
│   ├── profile.html        # User profile management
│   └── doctors.html        # Doctor recommendations
│
├── backend/
│   ├── server.js           # Node.js Express backend server
│   ├── ml_engine.py        # Core ML engine (merged)
│   ├── ml_analysis.py      # Base ML analysis
│   ├── ml_analysis_personalized.py  # Personalized ML analysis
│   ├── ml_analysis_predictive.py    # Predictive ML analysis
│   ├── ml_analysis_advanced.py      # Advanced ML features
│   ├── package.json        # Node.js dependencies
│   ├── ml_requirements.txt # Python ML dependencies
│   ├── requirements.txt    # Python dependencies
│   ├── .env.example        # Environment variables template
│   └── datasets/
│       ├── sensor_anomaly_dataset.csv       # Sensor anomaly training data
│       ├── respiratory_disease_dataset.csv  # Respiratory disease training data
│       └── time_series_health_dataset.csv   # Time series trend data
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | HTML, Tailwind CSS, JavaScript, Chart.js |
| Backend | Node.js, Express.js |
| Database | Firebase Firestore |
| IoT Data | ThingSpeak API |
| ML | Python, scikit-learn (Isolation Forest, Random Forest, Gradient Boosting) |
| Email | Gmail OAuth2 via Nodemailer |
| Auth | OTP-based with bcrypt password hashing |

---

## ML Algorithms

| Algorithm | Purpose | Accuracy |
|-----------|---------|----------|
| Isolation Forest | Sensor anomaly detection | 90.9% |
| Random Forest | Respiratory disease prediction | 94.0% |
| Gradient Boosting | Future vital signs prediction | 75% confidence |

**Conditions Detected:** Normal, Asthma, COPD, Pneumonia, Early Risk

---

## Setup Instructions

### Prerequisites
- Node.js v18+
- Python 3.8+
- Firebase project with Firestore enabled
- ThingSpeak account with IoT channel

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/iot-health-monitor.git
cd iot-health-monitor
```

### 2. Install Node.js Dependencies
```bash
cd backend
npm install
```

### 3. Install Python ML Dependencies
```bash
pip install -r ml_requirements.txt
```

### 4. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env with your actual credentials
```

### 5. Add Firebase Service Account
- Download `serviceAccountKey.json` from your Firebase project
- Place it in the `backend/` folder

### 6. Update ThingSpeak Credentials
In `frontend/dashboard.html`, update:
```javascript
const channelId = 'YOUR_CHANNEL_ID';
const readApiKey = 'YOUR_READ_API_KEY';
```

### 7. Start the Backend Server
```bash
cd backend
node server.js
```

### 8. Open the Frontend
Open `frontend/index.html` in your browser.

---

## Vital Sign Thresholds

| Vital Sign | Normal | Mild | Critical |
|------------|--------|------|----------|
| Heart Rate | 60–100 BPM | <60 or >100 | <42 or >130 |
| SpO₂ | >94% | 90–94% | <90% |
| Respiration Rate | 12–20/min | <12 or >20 | <8.4 or >26 |
| Blood Glucose | 70–140 mg/dL | <70 or >140 | <49 or >182 |

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `PORT` | Server port (default: 3000) |
| `GMAIL_CLIENT_ID` | Gmail OAuth2 Client ID |
| `GMAIL_CLIENT_SECRET` | Gmail OAuth2 Client Secret |
| `GMAIL_REFRESH_TOKEN` | Gmail OAuth2 Refresh Token |
| `GMAIL_USER` | Gmail address for sending emails |
| `TWILIO_ACCOUNT_SID` | Twilio Account SID (optional) |
| `TWILIO_AUTH_TOKEN` | Twilio Auth Token (optional) |

---

## Important Notes

- **Do NOT commit** your `.env` file or `serviceAccountKey.json` to GitHub
- The ML datasets are synthetic, generated based on medical literature patterns
- This project is for **educational/research purposes** — not for clinical medical use
- For production use, real validated medical datasets and doctor approval are required

---

## License

MIT License — free to use for educational and research purposes.
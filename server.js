const express = require('express');
const bodyParser = require('body-parser');
const nodemailer = require('nodemailer');
const cors = require('cors');
const bcrypt = require('bcrypt');
require('dotenv').config();

// Add global error handlers to prevent crashes
process.on('uncaughtException', (error) => {
    console.error('Uncaught Exception:', error);
    console.error('Server will continue running...');
});

process.on('unhandledRejection', (reason, promise) => {
    console.error('Unhandled Rejection at:', promise, 'reason:', reason);
    console.error('Server will continue running...');
});

// Firebase Admin SDK for Database Access
const admin = require('firebase-admin');

// --- FIREBASE SETUP ---
// NOTE: You must ensure 'serviceAccountKey.json' is present and correct.
let serviceAccount;
try {
    serviceAccount = require('./serviceAccountKey.json');
    console.log('✅ Service account key loaded successfully');
} catch (error) {
    console.error('❌ Failed to load serviceAccountKey.json:', error.message);
    console.error('Please ensure the file exists and is valid JSON');
    process.exit(1);
}

try {
    admin.initializeApp({
        credential: admin.credential.cert(serviceAccount)
    });
    console.log('✅ Firebase Admin initialized successfully');
} catch (error) {
    console.error('❌ Failed to initialize Firebase Admin:', error.message);
    process.exit(1);
}

const db = admin.firestore();
// --- END FIREBASE SETUP ---

// --- OTP / Email Setup (Using Nodemailer with Gmail credentials) ---
const { google } = require('googleapis');
const OAuth2 = google.auth.OAuth2;

const oauth2Client = new OAuth2(
    process.env.GMAIL_CLIENT_ID,
    process.env.GMAIL_CLIENT_SECRET,
    "https://developers.google.com/oauthplayground"
);

oauth2Client.setCredentials({
    refresh_token: process.env.GMAIL_REFRESH_TOKEN
});

// Helper function to reliably get the access token
const getAccessToken = () => {
    return new Promise((resolve, reject) => {
        oauth2Client.getAccessToken((err, token) => {
            if (err) {
                console.error('Failed to retrieve access token:', err);
                // NOTE: If this fails, check .env values and refresh token validity.
                return reject(err);
            }
            resolve(token);
        });
    });
};

let transporter;

async function setupTransporter() {
    const accessToken = await getAccessToken();

    transporter = nodemailer.createTransport({
        service: 'gmail',
        auth: {
            type: 'OAuth2',
            user: process.env.GMAIL_USER,
            clientId: process.env.GMAIL_CLIENT_ID,
            clientSecret: process.env.GMAIL_CLIENT_SECRET,
            refreshToken: process.env.GMAIL_REFRESH_TOKEN,
            accessToken: accessToken,
        },
    });
}
// --- END OTP / Email Setup ---

const app = express();
const PORT = process.env.PORT || 3000;
const SALT_ROUNDS = 10;

// Middleware
app.use(cors());
app.use(bodyParser.json());

// Temporary store for OTPs (In a real app, use Redis or a secure DB cache)
const otpStore = {};

// --- VITAL SIGNS ANALYSIS FUNCTIONS ---

/**
 * Utility function to get the latest reading from the previous day.
 * Used for comparative analysis like acute SpO2 drop detection.
 */
async function getPreviousDayReading(userId) {
    const today = new Date();
    today.setHours(0, 0, 0, 0); // Start of today

    try {
        // Query for the single latest reading that occurred BEFORE the start of today
        const snapshot = await db.collection('readings')
            .where('userId', '==', userId)
            .where('timestamp', '<', admin.firestore.Timestamp.fromDate(today))
            .orderBy('timestamp', 'desc')
            .limit(1)
            .get();

        if (!snapshot.empty) {
            const data = snapshot.docs[0].data();
            // Convert Firebase Timestamp to a standard number for easy comparison
            data.timestamp = data.timestamp ? data.timestamp.toMillis() : null;
            return data; 
        }
        return null; // No previous reading found
    } catch (error) {
        console.error('Error fetching previous day reading:', error);
        return null;
    }
}

/**
 * Analyzes SpO2 levels and checks for acute hypoxia conditions.
 * @param {number} spo2 - Current SpO2 percentage.
 * @param {number | null} previousDaySpo2 - SpO2 reading from the previous day's last entry.
 * @returns {{status: string, message: string}}
 */
function checkSpo2Status(spo2, previousDaySpo2) {
    let status = 'normal';
    let message = 'Oxygen saturation is within the normal range (95% or higher).';
    
    // Condition 1: Immediate Hypoxia based on current level
    if (spo2 < 90) {
        status = 'critical';
        message = `Severe Hypoxia detected! SpO2 (${spo2}%) is dangerously low (below 90%). Immediate medical attention is required.`;
    } else if (spo2 >= 90 && spo2 < 92) {
        status = 'warning';
        message = `Moderate Hypoxia risk. SpO2 (${spo2}%) is low (90-92%). Closely monitor breathing and seek medical advice.`;
    } else if (spo2 >= 92 && spo2 < 95) {
        status = 'mild';
        message = `Mild concern. SpO2 (${spo2}%) is slightly low (92-95%).`;
    }

    // Condition 2: Acute Hypoxia Drop (as requested: Yesterday >= 92 AND Today <= 50)
    // This logic takes precedence and overwrites any milder status.
    if (previousDaySpo2 !== null) {
        if (previousDaySpo2 >= 92 && spo2 <= 50) {
            status = 'critical'; 
            message = `ACUTE HYPOXIA DROP DETECTED! SpO2 plunged from ${previousDaySpo2}% yesterday to ${spo2}% today. THIS IS A SEVERE EMERGENCY. CALL GUARDIAN/EMERGENCY SERVICES NOW.`;
        } else {
             // General drop warning if not the acute extreme
            const delta = spo2 - previousDaySpo2;
            if (delta < -3 && spo2 < 95) {
                message += ` Note: Significant drop of ${Math.abs(delta)}% from yesterday's reading (${previousDaySpo2}%).`;
                // If the general status was normal, elevate it to mild/warning if there's a drop
                if (status === 'normal' || status === 'mild') status = 'warning'; 
            }
        }
    }
    
    return { status, message };
}

function checkHeartRateStatus(hr) {
    let status = 'normal';
    let message = 'Heart rate is stable.';

    if (hr > 120) {
        status = 'critical';
        message = 'Tachycardia: Heart rate is dangerously high (>120 BPM). Seek urgent medical help.';
    } else if (hr > 100) {
        status = 'warning';
        message = 'Elevated: Heart rate is high (>100 BPM). May indicate stress or illness.';
    } else if (hr < 40) {
        status = 'critical';
        message = 'Bradycardia: Heart rate is dangerously low (<40 BPM). Seek urgent medical help.';
    } else if (hr < 60) {
        status = 'mild';
        message = 'Low: Heart rate is slightly low (<60 BPM).';
    }

    return { status, message };
}

function checkRespirationRateStatus(rr) {
    let status = 'normal';
    let message = 'Respiration rate is normal (12-20 breaths/min).';

    if (rr > 25 || rr < 8) {
        status = 'critical';
        message = 'Severe Abnormality: Respiration rate is dangerously high or low. SEEK EMERGENCY CARE.';
    } else if (rr > 20) {
        status = 'warning';
        message = 'Tachypnea: Respiration rate is high (>20 breaths/min).';
    } else if (rr < 12) {
        status = 'mild';
        message = 'Bradypnea: Respiration rate is low (<12 breaths/min).';
    }
    
    return { status, message };
}

function checkBloodGlucoseStatus(bg) {
    let status = 'normal';
    let message = 'Blood glucose is within target range.';

    if (bg > 300 || bg < 40) {
        status = 'critical';
        message = 'Diabetic Emergency: Glucose is dangerously high or low. Immediate treatment required.';
    } else if (bg > 180) {
        status = 'warning';
        message = 'Hyperglycemia: Glucose is high (>180 mg/dL).';
    } else if (bg < 70) {
        status = 'warning';
        message = 'Hypoglycemia: Glucose is low (<70 mg/dL). Take quick-acting carbohydrates.';
    }

    return { status, message };
}

/**
 * Determines the single overall status based on the worst individual status.
 * Now includes SpO2 status.
 */
function checkVitalsStatus(hrStatus, rrStatus, bgStatus, spo2Status) {
    const statuses = [hrStatus, rrStatus, bgStatus, spo2Status];

    if (statuses.includes('critical')) {
        return 'critical';
    }
    if (statuses.includes('warning')) {
        return 'warning';
    }
    if (statuses.includes('mild')) {
        return 'mild';
    }
    return 'normal';
}

// --- END VITAL SIGNS ANALYSIS FUNCTIONS ---

// --- API ENDPOINTS ---

// 1. Send OTP (Registration Step 1)
app.post('/api/send-otp', async (req, res) => {
    const { userName, email } = req.body;
    
    // Validate required fields
    if (!userName || !email) {
        return res.status(400).json({ 
            success: false, 
            message: 'Username and email are required.' 
        });
    }
    
    const otpCode = Math.floor(100000 + Math.random() * 900000).toString();
    otpStore[userName] = otpCode;
    console.log(`Generated OTP for ${userName}: ${otpCode}`); // For testing/debugging

    // 1. Check if username exists
    try {
        const doc = await db.collection('users').doc(userName).get();
        if (doc.exists) {
            return res.status(400).json({ success: false, message: 'Username already exists.' });
        }
    } catch (error) {
        console.error("Firestore Check User Error:", error);
        return res.status(500).json({ success: false, message: 'Server error during user check.' });
    }

    // 2. Email sending logic
    const mailOptions = {
        from: process.env.GMAIL_USER,
        to: email,
        subject: 'Health Monitor Registration OTP',
        text: `Your One-Time Password (OTP) for Health Monitor registration is: ${otpCode}. This code is valid for 5 minutes.`,
        html: `<p>Your One-Time Password (OTP) for Health Monitor registration is: <strong>${otpCode}</strong>. This code is valid for 5 minutes.</p>`,
    };

    try {
        if (!transporter) {
            return res.status(503).json({ 
                success: false, 
                message: 'Email service is currently unavailable. Please try again later or contact support.' 
            });
        }
        
        await transporter.sendMail(mailOptions);
        res.json({ success: true, message: 'OTP sent successfully.' });
    } catch (error) {
        console.error('Nodemailer Send Mail Error:', error);
        res.status(500).json({ success: false, message: 'Failed to send OTP email.' });
    }
});

// 2. Registration (Registration Step 2)
app.post('/api/register', async (req, res) => {
    const { userName, password, otp, age, phone, whatsapp, guardianName, guardianRelation, guardianPhone, guardianWhatsApp, guardianEmail } = req.body;
    
    // Validate required fields
    if (!userName || !password || !otp) {
        return res.status(400).json({ 
            success: false, 
            message: 'Username, password, and OTP are required.' 
        });
    }
    
    const storedOtp = otpStore[userName];

    if (!storedOtp || storedOtp !== otp) {
        return res.status(400).json({ success: false, message: 'Invalid or expired OTP.' });
    }

    delete otpStore[userName]; // OTP consumed

    try {
        // 1. Check if user exists
        const doc = await db.collection('users').doc(userName).get();
        if (doc.exists) {
            return res.status(400).json({ success: false, message: 'Username already exists.' });
        }

        // 2. Hash password
        const hashedPassword = await bcrypt.hash(password, SALT_ROUNDS);

        // 3. Create user object with all registration data
        const newUser = {
            userName,
            password: hashedPassword,
            isEmailVerified: true, // Auto-verified via OTP flow
            age: age ? parseInt(age) : null,
            contactPhone: phone || null,
            whatsappNumber: whatsapp || phone || null,
            guardian: {
                name: guardianName || null,
                relationship: guardianRelation || null,
                phone: guardianPhone || null,
                whatsapp: guardianWhatsApp || guardianPhone || null,
                email: guardianEmail || null
            },
            guardianEmail: guardianEmail || null, // For easy access
            guardianPhone: guardianPhone || null, // For easy access
            guardianWhatsApp: guardianWhatsApp || guardianPhone || null, // For easy access
            createdAt: admin.firestore.FieldValue.serverTimestamp(),
            updatedAt: admin.firestore.FieldValue.serverTimestamp()
        };

        // 4. Save to Firestore
        await db.collection('users').doc(userName).set(newUser);

        // Remove sensitive data before sending back
        const userResponse = { ...newUser };
        delete userResponse.password;

        res.json({ success: true, message: 'Registration successful.', user: userResponse });

    } catch (error) {
        console.error("Firestore Registration Error:", error);
        res.status(500).json({ success: false, message: 'Server error during registration.' });
    }
});

// 3. Login
app.post('/api/login', async (req, res) => {
    const { userName, password } = req.body;

    try {
        // 1. Fetch user by userName
        const userDoc = await db.collection('users').doc(userName).get();

        if (!userDoc.exists) {
            return res.status(401).json({ success: false, message: 'Invalid username or password.' });
        }

        const user = userDoc.data();

        // 2. Compare password
        const isMatch = await bcrypt.compare(password, user.password);

        if (!isMatch) {
            return res.status(401).json({ success: false, message: 'Invalid username or password.' });
        }

        // 3. Successful login
        const userResponse = { ...user };
        delete userResponse.password; // Remove sensitive data

        res.json({ success: true, message: 'Login successful.', user: userResponse });

    } catch (error) {
        console.error("Firestore Login Error:", error);
        res.status(500).json({ success: false, message: 'Server error during login.' });
    }
});

// 4. Send Email Verification Link (If needed for future features)
app.post('/api/verify-email', async (req, res) => {
    const { email } = req.body;
    // ... (Placeholder for email verification link logic)
    res.json({ success: true, message: 'Verification link sent to email (simulated).' });
});

// 5. Get History
app.get('/api/history/:userId', async (req, res) => {
    const userId = req.params.userId;

    try {
        // Fetch health readings for the user
        const snapshot = await db.collection('readings')
            .where('userId', '==', userId)
            .orderBy('timestamp', 'desc') // Order by latest first
            .limit(50) // Limit to a reasonable number for performance
            .get();

        const history = snapshot.docs.map(doc => {
            const data = doc.data();
            // Convert Firebase Timestamp to ISO string for the frontend
            const timestamp = data.timestamp ? data.timestamp.toDate().toISOString() : new Date().toISOString();
            return {
                id: doc.id,
                ...data,
                timestamp
            };
        });

        res.json({ success: true, history: history });
    } catch (error) {
        console.error('Firestore History Fetch Error:', error);
        // Ensure you have an index on 'userId' and 'timestamp' in Firestore
        res.status(500).json({ success: false, message: 'Server error during history lookup. Check Firebase index is active.' });
    }
});

// 6. Get User Profile
app.get('/api/profile/:userName', async (req, res) => {
    const userName = req.params.userName;

    try {
        const doc = await db.collection('users').doc(userName).get();

        if (!doc.exists) {
            return res.status(404).json({ success: false, message: 'User not found.' });
        }

        const user = doc.data();
        delete user.password; // Never send the password hash

        res.json({ success: true, user });
    } catch (error) {
        console.error("Firestore Fetch Profile Error:", error);
        res.status(500).json({ success: false, message: 'Server error during profile fetch.' });
    }
});

// 7. Update User Profile
app.put('/api/profile/:userName', async (req, res) => {
    const userName = req.params.userName;
    const updateData = req.body;

    try {
        const userRef = db.collection('users').doc(userName);
        const updateObject = {
            age: updateData.age,
            contactPhone: updateData.contactPhone,
            whatsappNumber: updateData.whatsappNumber,
            isEmailVerified: updateData.isEmailVerified,
            'guardian.name': updateData.guardianName,
            'guardian.relationship': updateData.guardianRelationship,
            'guardian.phone': updateData.guardianPhone,
            'guardian.whatsapp': updateData.guardianWhatsApp,
            guardianPhone: updateData.guardianPhone, // For easy access
            guardianWhatsApp: updateData.guardianWhatsApp, // For easy access
            updatedAt: admin.firestore.FieldValue.serverTimestamp()
        };

        // Clean up undefined values before updating
        Object.keys(updateObject).forEach(key => updateObject[key] === undefined && delete updateObject[key]);

        await userRef.update(updateObject);

        res.json({ success: true, message: 'Profile updated successfully.' });
    } catch (error) {
        console.error("Firestore Update Profile Error:", error);
        res.status(500).json({ success: false, message: 'Server error during profile update.' });
    }
});

// 8. Get Latest Reading
app.get('/api/latest-reading/:userId', async (req, res) => {
    const userId = req.params.userId;

    try {
        const snapshot = await db.collection('readings')
            .where('userId', '==', userId)
            .orderBy('timestamp', 'desc')
            .limit(1)
            .get();

        if (snapshot.empty) {
            return res.json({ success: true, reading: null, message: 'No past readings found.' });
        }

        const reading = snapshot.docs[0].data();
        reading.id = snapshot.docs[0].id;
        reading.timestamp = reading.timestamp ? reading.timestamp.toDate().toISOString() : new Date().toISOString();

        res.json({ success: true, reading: reading });
    } catch (error) {
        console.error('Firestore Latest Reading Fetch Error:', error);
        res.status(500).json({ success: false, message: 'Server error during latest reading lookup.' });
    }
});

// 8.5. Get IoT Reading with Duplicate Detection
app.get('/api/iot-reading/:userId', async (req, res) => {
    const userId = req.params.userId;

    try {
        // First, fetch the latest IoT sensor data from ThingSpeak
        const channelId = '3160819';
        const readApiKey = '19ZKAD6WI893SM9M';
        const thingspeakUrl = `https://api.thingspeak.com/channels/${channelId}/feeds/last.json?api_key=${readApiKey}`;
        
        let iotData;
        try {
            const response = await fetch(thingspeakUrl);
            if (!response.ok) throw new Error(`ThingSpeak API error: ${response.status}`);
            const data = await response.json();
            
            iotData = {
                heart_rate: parseInt(data.field1) || 0,
                spo2: parseInt(data.field2) || 0,
                temperature: parseFloat(data.field3) || 0,
                blood_glucose: parseInt(data.field4) || 0,
                respiration_rate: parseInt(data.field5) || 0,
                timestamp: data.created_at
            };
        } catch (fetchError) {
            console.error('ThingSpeak fetch error:', fetchError);
            return res.json({ 
                success: false, 
                message: 'Unable to fetch IoT sensor data',
                hasReading: false 
            });
        }

        // Check if all values are zero (no real reading)
        const hasValidReading = iotData.heart_rate > 0 || iotData.spo2 > 0 || 
                               iotData.blood_glucose > 0 || iotData.respiration_rate > 0;
        
        if (!hasValidReading) {
            return res.json({ 
                success: true, 
                message: 'No reading taken at present',
                hasReading: false 
            });
        }

        // Check 1: Is this reading already used by another user?
        const crossUserSnapshot = await db.collection('readings')
            .where('heart_rate', '==', iotData.heart_rate)
            .where('spo2', '==', iotData.spo2)
            .where('blood_glucose', '==', iotData.blood_glucose)
            .where('respiration_rate', '==', iotData.respiration_rate)
            .get();

        const usedByOtherUser = crossUserSnapshot.docs.some(doc => doc.data().userId !== userId);
        
        if (usedByOtherUser) {
            console.log(`Reading already used by another user for ${userId}`);
            return res.json({ 
                success: true, 
                message: 'No reading taken at present',
                hasReading: false,
                reason: 'Reading already used by another user'
            });
        }

        // Check 2: Is this the same as current user's previous reading?
        const userSnapshot = await db.collection('readings')
            .where('userId', '==', userId)
            .orderBy('timestamp', 'desc')
            .limit(1)
            .get();

        if (!userSnapshot.empty) {
            const lastReading = userSnapshot.docs[0].data();
            const isSameReading = 
                lastReading.heart_rate === iotData.heart_rate &&
                lastReading.spo2 === iotData.spo2 &&
                lastReading.blood_glucose === iotData.blood_glucose &&
                lastReading.respiration_rate === iotData.respiration_rate;

            if (isSameReading) {
                console.log(`Same reading as previous for user ${userId}`);
                return res.json({ 
                    success: true, 
                    message: 'No reading taken at present',
                    hasReading: false,
                    reason: 'Same as previous reading'
                });
            }
        }

        // If we get here, it's a new, unique reading
        res.json({ 
            success: true, 
            reading: iotData,
            hasReading: true,
            message: 'New reading available'
        });

    } catch (error) {
        console.error('IoT Reading with Duplicate Detection Error:', error);
        res.status(500).json({ 
            success: false, 
            message: 'Server error during IoT reading check.',
            hasReading: false 
        });
    }
});

// 8.6. Personalized ML Analysis Endpoint
app.post('/api/ml-analysis-personalized', async (req, res) => {
    const { readings, userId } = req.body;
    
    if (!readings || !userId) {
        return res.status(400).json({ 
            success: false, 
            message: 'Readings data and userId are required' 
        });
    }

    try {
        // First, get user's historical data
        let userHistory = [];
        
        try {
            const snapshot = await db.collection('readings')
                .where('userId', '==', userId)
                .orderBy('timestamp', 'desc')
                .limit(20) // Get last 20 readings for analysis
                .get();

            userHistory = snapshot.docs.map(doc => {
                const data = doc.data();
                return {
                    heart_rate: data.heart_rate || 0,
                    spo2: data.spo2 || 0,
                    blood_glucose: data.blood_glucose || 0,
                    respiration_rate: data.respiration_rate || 0,
                    temperature: data.temperature || 98.6,
                    timestamp: data.timestamp ? data.timestamp.toDate().toISOString() : new Date().toISOString()
                };
            });
        } catch (historyError) {
            console.warn('Could not fetch user history:', historyError);
            // Continue with empty history
        }

        const { spawn } = require('child_process');
        const path = require('path');
        
        // Prepare data for Python script
        const currentReadingJson = JSON.stringify(readings);
        const userHistoryJson = JSON.stringify(userHistory);
        
        // Spawn Python process for personalized analysis
        const pythonProcess = spawn('python', [
            path.join(__dirname, 'ml_analysis_personalized.py'),
            currentReadingJson,
            userHistoryJson
        ]);
        
        let pythonOutput = '';
        let pythonError = '';
        
        pythonProcess.stdout.on('data', (data) => {
            pythonOutput += data.toString();
        });
        
        pythonProcess.stderr.on('data', (data) => {
            pythonError += data.toString();
        });
        
        pythonProcess.on('close', (code) => {
            if (code !== 0) {
                console.error('Personalized ML Analysis Error:', pythonError);
                return res.status(500).json({ 
                    success: false, 
                    message: 'Personalized ML analysis failed',
                    error: pythonError 
                });
            }
            
            try {
                const mlResults = JSON.parse(pythonOutput);
                res.json({ 
                    success: true, 
                    analysis: mlResults,
                    user_id: userId,
                    history_count: userHistory.length
                });
            } catch (parseError) {
                console.error('Failed to parse personalized ML results:', parseError);
                res.status(500).json({ 
                    success: false, 
                    message: 'Failed to parse personalized ML analysis results' 
                });
            }
        });
        
    } catch (error) {
        console.error('Personalized ML Analysis Endpoint Error:', error);
        res.status(500).json({ 
            success: false, 
            message: 'Server error during personalized ML analysis' 
        });
    }
});

// 8.7. Predictive ML Analysis Endpoint (for Analysis Page)
app.post('/api/ml-analysis-predictive', async (req, res) => {
    const { readings, userId } = req.body;
    
    if (!readings || !userId) {
        return res.status(400).json({ 
            success: false, 
            message: 'Readings data and userId are required for predictive analysis' 
        });
    }

    try {
        // Get comprehensive user history for predictive analysis
        let userHistory = [];
        
        try {
            const snapshot = await db.collection('readings')
                .where('userId', '==', userId)
                .orderBy('timestamp', 'desc')
                .limit(50) // Get more history for better predictions
                .get();

            userHistory = snapshot.docs.map(doc => {
                const data = doc.data();
                return {
                    heart_rate: data.heart_rate || 0,
                    spo2: data.spo2 || 0,
                    blood_glucose: data.blood_glucose || 0,
                    respiration_rate: data.respiration_rate || 0,
                    temperature: data.temperature || 98.6,
                    timestamp: data.timestamp ? data.timestamp.toDate().toISOString() : new Date().toISOString()
                };
            });
        } catch (historyError) {
            console.warn('Could not fetch user history for predictive analysis:', historyError);
        }

        const { spawn } = require('child_process');
        const path = require('path');
        
        // Prepare data for predictive Python script
        const currentReadingJson = JSON.stringify(readings);
        const userHistoryJson = JSON.stringify(userHistory);
        
        // Spawn Python process for predictive analysis
        const pythonProcess = spawn('python', [
            path.join(__dirname, 'ml_analysis_predictive.py'),
            currentReadingJson,
            userHistoryJson
        ]);
        
        let pythonOutput = '';
        let pythonError = '';
        
        pythonProcess.stdout.on('data', (data) => {
            pythonOutput += data.toString();
        });
        
        pythonProcess.stderr.on('data', (data) => {
            pythonError += data.toString();
        });
        
        pythonProcess.on('close', (code) => {
            if (code !== 0) {
                console.error('Predictive ML Analysis Error:', pythonError);
                return res.status(500).json({ 
                    success: false, 
                    message: 'Predictive ML analysis failed',
                    error: pythonError 
                });
            }
            
            try {
                const mlResults = JSON.parse(pythonOutput);
                res.json({ 
                    success: true, 
                    analysis: mlResults,
                    user_id: userId,
                    history_count: userHistory.length,
                    analysis_type: 'predictive'
                });
            } catch (parseError) {
                console.error('Failed to parse predictive ML results:', parseError);
                res.status(500).json({ 
                    success: false, 
                    message: 'Failed to parse predictive ML analysis results' 
                });
            }
        });
        
    } catch (error) {
        console.error('Predictive ML Analysis Endpoint Error:', error);
        res.status(500).json({ 
            success: false, 
            message: 'Server error during predictive ML analysis' 
        });
    }
});

// 8.8. ML Analysis Endpoint (Original - for backward compatibility)
app.post('/api/ml-analysis', async (req, res) => {
    const { readings } = req.body;
    
    if (!readings) {
        return res.status(400).json({ 
            success: false, 
            message: 'Readings data is required' 
        });
    }

    try {
        const { spawn } = require('child_process');
        const path = require('path');
        
        // Prepare the readings data for Python script
        const readingsJson = JSON.stringify(readings);
        
        // Spawn Python process
        const pythonProcess = spawn('python', [
            path.join(__dirname, 'ml_analysis.py'),
            readingsJson
        ]);
        
        let pythonOutput = '';
        let pythonError = '';
        
        pythonProcess.stdout.on('data', (data) => {
            pythonOutput += data.toString();
        });
        
        pythonProcess.stderr.on('data', (data) => {
            pythonError += data.toString();
        });
        
        pythonProcess.on('close', (code) => {
            if (code !== 0) {
                console.error('Python ML Analysis Error:', pythonError);
                return res.status(500).json({ 
                    success: false, 
                    message: 'ML analysis failed',
                    error: pythonError 
                });
            }
            
            try {
                const mlResults = JSON.parse(pythonOutput);
                res.json({ 
                    success: true, 
                    analysis: mlResults 
                });
            } catch (parseError) {
                console.error('Failed to parse ML results:', parseError);
                res.status(500).json({ 
                    success: false, 
                    message: 'Failed to parse ML analysis results' 
                });
            }
        });
        
    } catch (error) {
        console.error('ML Analysis Endpoint Error:', error);
        res.status(500).json({ 
            success: false, 
            message: 'Server error during ML analysis' 
        });
    }
});

// 9. Save Reading (Used by API caller, potentially)
app.post('/api/save-reading', async (req, res) => {
    const reading = req.body;
    if (!reading.userId) {
        return res.status(400).json({ success: false, message: 'userId is required.' });
    }
    
    // Ensure timestamp is a Firestore Timestamp
    if (reading.timestamp) {
        reading.timestamp = admin.firestore.Timestamp.fromDate(new Date(reading.timestamp));
    } else {
        reading.timestamp = admin.firestore.FieldValue.serverTimestamp();
    }

    try {
        const docRef = await db.collection('readings').add(reading);
        res.json({ success: true, id: docRef.id, message: 'Reading saved successfully.' });
    } catch (error) {
        console.error('Firestore Save Reading Error:', error);
        res.status(500).json({ success: false, message: 'Server error during reading save.' });
    }
});

// 10. Analyze Reading and Save History
app.post('/api/analyze-reading', async (req, res) => {
    // UPDATED: Added spo2
    const { userId, heart_rate, respiration_rate, blood_glucose, spo2, location } = req.body;

    if (!userId) {
        return res.status(400).json({ success: false, message: 'userId is required for analysis.' });
    }

    // 1. Get previous reading for acute drop analysis
    let previousReading = await getPreviousDayReading(userId);
    const previousDaySpo2 = previousReading ? previousReading.spo2 : null;
    
    // 2. Check individual vital statuses
    const hrResult = checkHeartRateStatus(heart_rate);
    const rrResult = checkRespirationRateStatus(respiration_rate);
    const bgResult = checkBloodGlucoseStatus(blood_glucose);
    // NEW: SpO2 Check
    const spo2Result = checkSpo2Status(spo2, previousDaySpo2);
    
    // 3. Determine Overall Status (Now includes SpO2 status)
    const overallStatus = checkVitalsStatus(
        hrResult.status,
        rrResult.status,
        bgResult.status,
        spo2Result.status
    );

    // 4. Construct the reading object for storage
    const readingToSave = {
        userId,
        timestamp: admin.firestore.FieldValue.serverTimestamp(),
        heart_rate: heart_rate,
        respiration_rate: respiration_rate,
        blood_glucose: blood_glucose,
        spo2: spo2, // NEW: Save SpO2 value
        location: location,
        status_messages: {
            heart_rate: hrResult.message,
            respiration_rate: rrResult.message,
            blood_glucose: bgResult.message,
            spo2: spo2Result.message, // NEW: Save SpO2 message
        },
        status: {
            heart_rate: hrResult.status,
            respiration_rate: rrResult.status,
            blood_glucose: bgResult.status,
            spo2: spo2Result.status, // NEW: Save SpO2 status
            overall: overallStatus
        }
    };

    try {
        // 5. Save the reading to history
        await db.collection('readings').add(readingToSave);

        // 6. Return analysis results
        res.json({ 
            success: true, 
            message: 'Reading analyzed and saved.',
            analysis: {
                heart_rate: hrResult.status,
                respiration_rate: rrResult.status,
                blood_glucose: bgResult.status,
                spo2: spo2Result.status, // NEW: return SpO2 status
                overall: overallStatus
            }
        });
    } catch (error) {
        console.error('Firestore Analyze/Save Reading Error:', error);
        res.status(500).json({ success: false, message: 'Server error during analysis and save.' });
    }
});

// 11. Send WhatsApp Alert
app.post('/api/send-whatsapp-alert', async (req, res) => {
    const { recipientPhone, userName, alertMessage, overallStatus } = req.body;

    if (!recipientPhone || !userName || !alertMessage) {
        return res.status(400).json({ 
            success: false, 
            message: 'Missing required fields: recipientPhone, userName, or alertMessage' 
        });
    }

    // Format WhatsApp message
    const whatsappMessage = `
🏥 *Health Monitor Alert*

👤 Patient: ${userName}
⚠️ Status: ${overallStatus.toUpperCase()}

📋 Alert Details:
${alertMessage}

🕐 Time: ${new Date().toLocaleString()}

---
This is an automated health alert from Health Monitor System.
    `.trim();

    console.log('📱 WhatsApp Alert:');
    console.log(`To: ${recipientPhone}`);
    console.log(`Message: ${whatsappMessage}`);

    // Check if Twilio is configured
    const twilioConfigured = process.env.TWILIO_ACCOUNT_SID && 
                            process.env.TWILIO_AUTH_TOKEN && 
                            process.env.TWILIO_WHATSAPP_FROM;

    if (twilioConfigured) {
        try {
            // Twilio WhatsApp Integration
            const accountSid = process.env.TWILIO_ACCOUNT_SID;
            const authToken = process.env.TWILIO_AUTH_TOKEN;
            const twilioWhatsAppFrom = process.env.TWILIO_WHATSAPP_FROM;
            
            // Dynamically require twilio (only if configured)
            const twilio = require('twilio');
            const client = twilio(accountSid, authToken);
            
            // Format phone number for WhatsApp
            const formattedTo = recipientPhone.startsWith('whatsapp:') 
                ? recipientPhone 
                : `whatsapp:${recipientPhone}`;
            
            // Send WhatsApp message
            const message = await client.messages.create({
                from: twilioWhatsAppFrom,
                to: formattedTo,
                body: whatsappMessage
            });

            console.log('✅ WhatsApp message sent successfully! SID:', message.sid);
            
            return res.json({ 
                success: true, 
                message: 'WhatsApp alert sent successfully',
                recipient: recipientPhone,
                messageSid: message.sid
            });
        } catch (error) {
            console.error('❌ Twilio WhatsApp Error:', error.message);
            
            // Still return success but with note about failure
            return res.json({ 
                success: true, 
                message: 'WhatsApp alert logged (sending failed)',
                recipient: recipientPhone,
                error: error.message,
                note: 'Check Twilio credentials and phone number format'
            });
        }
    } else {
        // Twilio not configured - just log
        console.log('ℹ️  Twilio not configured. To enable WhatsApp sending:');
        console.log('   1. npm install twilio');
        console.log('   2. Add TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_WHATSAPP_FROM to .env');
        console.log('   3. Restart server');
        
        return res.json({ 
            success: true, 
            message: 'WhatsApp alert logged (Twilio not configured)',
            recipient: recipientPhone,
            note: 'To enable actual WhatsApp sending, configure Twilio credentials in .env'
        });
    }
});

// 12. Send Health Alert Email to Guardian
app.post('/api/send-alert', async (req, res) => {
    const { recipientEmail, userName, alertMessage, overallStatus } = req.body;

    if (!recipientEmail || !userName || !alertMessage) {
        return res.status(400).json({ 
            success: false, 
            message: 'Missing required fields: recipientEmail, userName, or alertMessage' 
        });
    }

    // Determine email styling based on status
    let statusColor, statusIcon, statusText;
    switch(overallStatus.toLowerCase()) {
        case 'critical':
            statusColor = '#dc2626';
            statusIcon = '🚨';
            statusText = 'CRITICAL ALERT';
            break;
        case 'warning':
            statusColor = '#f59e0b';
            statusIcon = '⚠️';
            statusText = 'WARNING';
            break;
        case 'mild':
            statusColor = '#eab308';
            statusIcon = '⚡';
            statusText = 'MILD CONCERN';
            break;
        default:
            statusColor = '#10b981';
            statusIcon = '✅';
            statusText = 'NORMAL';
    }

    const mailOptions = {
        from: process.env.GMAIL_USER,
        to: recipientEmail,
        subject: `${statusIcon} Health Alert for ${userName} - ${statusText}`,
        html: `
            <!DOCTYPE html>
            <html>
            <head>
                <style>
                    body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
                    .container { max-width: 600px; margin: 0 auto; padding: 20px; }
                    .header { background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); color: white; padding: 30px; text-align: center; border-radius: 10px 10px 0 0; }
                    .content { background: #f9fafb; padding: 30px; border: 1px solid #e5e7eb; }
                    .alert-box { background: white; border-left: 5px solid ${statusColor}; padding: 20px; margin: 20px 0; border-radius: 5px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
                    .status-badge { display: inline-block; background: ${statusColor}; color: white; padding: 8px 16px; border-radius: 20px; font-weight: bold; margin: 10px 0; }
                    .footer { background: #1f2937; color: #9ca3af; padding: 20px; text-align: center; font-size: 12px; border-radius: 0 0 10px 10px; }
                    .button { display: inline-block; background: #3b82f6; color: white; padding: 12px 24px; text-decoration: none; border-radius: 5px; margin: 10px 0; }
                    .timestamp { color: #6b7280; font-size: 14px; margin-top: 15px; }
                </style>
            </head>
            <body>
                <div class="container">
                    <div class="header">
                        <h1>🏥 Health Monitor Alert</h1>
                        <p>Real-time health monitoring notification</p>
                    </div>
                    
                    <div class="content">
                        <div class="alert-box">
                            <h2 style="color: ${statusColor}; margin-top: 0;">${statusIcon} ${statusText}</h2>
                            <p><strong>Patient:</strong> ${userName}</p>
                            <div class="status-badge">${overallStatus.toUpperCase()}</div>
                            <p style="font-size: 16px; margin: 15px 0;"><strong>Alert Details:</strong></p>
                            <p style="background: #fef3c7; padding: 15px; border-radius: 5px; border-left: 3px solid #f59e0b;">
                                ${alertMessage}
                            </p>
                        </div>

                        <h3>📋 Recommended Actions:</h3>
                        <ul>
                            ${overallStatus.toLowerCase() === 'critical' ? 
                                '<li><strong>Contact the patient immediately</strong></li><li>Consider calling emergency services if symptoms are present</li><li>Ensure patient takes prescribed medications</li>' :
                                '<li>Check in with the patient</li><li>Monitor for any symptoms</li><li>Schedule a doctor appointment if needed</li>'
                            }
                            <li>Review detailed readings in the Health Monitor dashboard</li>
                        </ul>

                        <div style="text-align: center; margin: 30px 0;">
                            <a href="http://localhost:8000/dashboard.html" class="button">View Full Dashboard</a>
                        </div>

                        <div class="timestamp">
                            <strong>Alert Time:</strong> ${new Date().toLocaleString('en-US', { 
                                weekday: 'long', 
                                year: 'numeric', 
                                month: 'long', 
                                day: 'numeric', 
                                hour: '2-digit', 
                                minute: '2-digit',
                                timeZoneName: 'short'
                            })}
                        </div>
                    </div>

                    <div class="footer">
                        <p><strong>Health Monitor System</strong></p>
                        <p>This is an automated health alert. Please do not reply to this email.</p>
                        <p>If you believe this is an error, please contact the patient directly.</p>
                        <p style="margin-top: 15px;">© 2024 Health Monitor. All rights reserved.</p>
                    </div>
                </div>
            </body>
            </html>
        `,
        text: `
Health Monitor Alert - ${statusText}

Patient: ${userName}
Status: ${overallStatus.toUpperCase()}

Alert Details:
${alertMessage}

Recommended Actions:
${overallStatus.toLowerCase() === 'critical' ? 
    '- Contact the patient immediately\n- Consider calling emergency services if symptoms are present' :
    '- Check in with the patient\n- Monitor for any symptoms'
}
- Review detailed readings in the Health Monitor dashboard

Alert Time: ${new Date().toLocaleString()}

---
This is an automated health alert from Health Monitor System.
        `
    };

    try {
        if (!transporter) {
            console.warn(`Health alert email skipped - email service unavailable for user ${userName}`);
            return res.json({ 
                success: true, 
                message: 'Health alert logged (email service unavailable)',
                recipient: recipientEmail
            });
        }
        
        await transporter.sendMail(mailOptions);
        console.log(`Health alert email sent to ${recipientEmail} for user ${userName}`);
        res.json({ 
            success: true, 
            message: 'Health alert email sent successfully.',
            recipient: recipientEmail
        });
    } catch (error) {
        console.error('Email Send Error:', error);
        res.status(500).json({ 
            success: false, 
            message: 'Failed to send health alert email.',
            error: error.message 
        });
    }
});


// --- SERVER STARTUP ---
async function startServer() {
    try {
        console.log('🚀 Starting server...');
        
        // Try to setup email transporter, but don't fail if it doesn't work
        try {
            await setupTransporter();
            console.log('✅ Email transporter initialized successfully');
        } catch (emailError) {
            console.warn('⚠️ Email transporter failed to initialize:', emailError.message);
            console.warn('📧 Email notifications will be disabled, but server will continue');
            transporter = null; // Set to null so we know emails are disabled
        }
        
        app.listen(PORT, () => {
            console.log(`✅ Server running on port ${PORT}`);
            console.log('🌐 Access your app at: http://localhost:' + PORT);
        });
    } catch (error) {
        console.error('\n❌ SERVER FAILED TO START');
        console.error('Reason:', error.message);
        process.exit(1);
    }
}

startServer();
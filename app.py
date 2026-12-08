from flask import Flask, render_template, request, redirect, url_for, Response
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
from datetime import datetime

app = Flask(__name__)
HISTORY_FILE = 'screening_history.csv'

# ---------------------------------------------------------
# 1. PANDAS DATASET GENERATION & ML MODEL TRAINING
# ---------------------------------------------------------
def init_system():
    np.random.seed(42)
    n = 800
    
    df = pd.DataFrame({
        'age': np.random.randint(25, 80, n),
        'gender': np.random.randint(0, 2, n),
        'bp': np.random.randint(95, 190, n),
        'cholesterol': np.random.randint(140, 340, n),
        'heart_rate': np.random.randint(60, 180, n),
        'blood_sugar': np.random.randint(75, 220, n),
        'bmi': np.round(np.random.uniform(18.0, 40.0, n), 1),
        'smoking': np.random.randint(0, 2, n),
        'activity': np.random.randint(0, 3, n)
    })

    risk_score = (
        (df['age'] > 50).astype(int) * 18 +
        (df['bp'] > 135).astype(int) * 22 +
        (df['cholesterol'] > 220).astype(int) * 20 +
        (df['blood_sugar'] > 125).astype(int) * 12 +
        (df['bmi'] > 28).astype(int) * 13 +
        (df['smoking'] == 1).astype(int) * 20 -
        (df['activity'] == 2).astype(int) * 12
    )
    df['target'] = (risk_score >= 45).astype(int)

    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)
    
    acc = round(accuracy_score(y_test, model.predict(X_test)) * 100, 1)
    return df, model, acc

dataset_df, ml_model, model_accuracy = init_system()

def save_to_history(record):
    df_new = pd.DataFrame([record])
    if os.path.exists(HISTORY_FILE):
        df_new.to_csv(HISTORY_FILE, mode='a', header=False, index=False)
    else:
        df_new.to_csv(HISTORY_FILE, mode='w', header=True, index=False)

# ---------------------------------------------------------
# PAGE 1: HOME / LANDING PAGE
# ---------------------------------------------------------
@app.route('/')
def home():
    total_records = len(dataset_df)
    high_risk_count = int(dataset_df['target'].sum())
    screened_count = 0
    if os.path.exists(HISTORY_FILE):
        screened_count = len(pd.read_csv(HISTORY_FILE))
        
    stats = {
        'total_dataset': total_records,
        'accuracy': model_accuracy,
        'high_risk_pct': round((high_risk_count / total_records) * 100, 1),
        'screened_count': screened_count
    }
    return render_template('home.html', stats=stats)

# ---------------------------------------------------------
# PAGE 2: SINGLE PATIENT AI RISK CHECKER
# ---------------------------------------------------------
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    result = None

    if request.method == 'POST':
        patient_name = request.form.get('patient_name', 'Anonymous').strip() or 'Anonymous'
        user_input = {
            'age': int(request.form['age']),
            'gender': int(request.form['gender']),
            'bp': int(request.form['bp']),
            'cholesterol': int(request.form['cholesterol']),
            'heart_rate': int(request.form['heart_rate']),
            'blood_sugar': int(request.form['blood_sugar']),
            'bmi': float(request.form['bmi']),
            'smoking': int(request.form['smoking']),
            'activity': int(request.form['activity'])
        }

        input_df = pd.DataFrame([user_input])
        prob = ml_model.predict_proba(input_df)[0][1]
        risk_percentage = round(prob * 100, 1)

        # Biological Heart Age Calculation
        age_offset = 0
        if user_input['bp'] > 130: age_offset += int((user_input['bp'] - 120) / 5)
        if user_input['cholesterol'] > 210: age_offset += int((user_input['cholesterol'] - 200) / 15)
        if user_input['bmi'] > 26: age_offset += int((user_input['bmi'] - 24) / 2)
        if user_input['smoking'] == 1: age_offset += 6
        if user_input['activity'] == 2: age_offset -= 4
        elif user_input['activity'] == 0: age_offset += 3

        heart_age = max(18, user_input['age'] + age_offset)
        age_diff = heart_age - user_input['age']

        # "What-If" Recovery Simulator
        ideal_input = user_input.copy()
        ideal_input['smoking'] = 0
        ideal_input['activity'] = 2
        ideal_input['bp'] = min(user_input['bp'], 120)
        ideal_input['cholesterol'] = min(user_input['cholesterol'], 190)
        ideal_input['bmi'] = min(user_input['bmi'], 24.0)

        optimized_prob = ml_model.predict_proba(pd.DataFrame([ideal_input]))[0][1]
        optimized_risk = round(optimized_prob * 100, 1)
        risk_drop = round(max(0, risk_percentage - optimized_risk), 1)

        if risk_percentage < 35:
            risk_level, badge_class = "Low Risk", "low"
            advice = "Aapka cardiovascular profile strong hai! Apni active lifestyle aur balanced diet maintain rakhein."
        elif risk_percentage < 65:
            risk_level, badge_class = "Moderate Risk", "moderate"
            advice = "Kuch health metrics warning zone mein hain. Daily 30-min walk add karein aur routine checkup karwayein."
        else:
            risk_level, badge_class = "High Risk", "high"
            advice = "High Alert! Multiple vitals risky zone mein hain. Kripya kisi qualified Cardiologist se consult karein."

        # Save to CSV History using Pandas
        save_to_history({
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M"),
            'name': patient_name,
            'age': user_input['age'],
            'gender': 'Male' if user_input['gender'] == 1 else 'Female',
            'bp': user_input['bp'],
            'cholesterol': user_input['cholesterol'],
            'bmi': user_input['bmi'],
            'smoking': 'Yes' if user_input['smoking'] == 1 else 'No',
            'risk_pct': risk_percentage,
            'risk_level': risk_level,
            'heart_age': heart_age
        })

        factors = [
            {'name': 'Blood Pressure (BP)', 'value': f"{user_input['bp']} mm Hg", 'healthy': "120 mm Hg", 'impact': min(100, max(10, int((user_input['bp'] - 90) * 1.1)))},
            {'name': 'Cholesterol Level', 'value': f"{user_input['cholesterol']} mg/dL", 'healthy': "< 200 mg/dL", 'impact': min(100, max(10, int((user_input['cholesterol'] - 130) * 0.6)))},
            {'name': 'BMI (Body Mass Index)', 'value': f"{user_input['bmi']} kg/m²", 'healthy': "18.5 - 24.9", 'impact': min(100, max(10, int((user_input['bmi'] - 18) * 4.5)))},
            {'name': 'Fasting Blood Sugar', 'value': f"{user_input['blood_sugar']} mg/dL", 'healthy': "< 100 mg/dL", 'impact': min(100, max(10, int((user_input['blood_sugar'] - 70) * 0.8)))},
            {'name': 'Smoking Status', 'value': 'Smoker' if user_input['smoking'] == 1 else 'Non-Smoker', 'healthy': 'Non-Smoker', 'impact': 92 if user_input['smoking'] == 1 else 10},
            {'name': 'Physical Inactivity', 'value': ['Sedentary (Low)', 'Moderate', 'Active (High)'][user_input['activity']], 'healthy': 'Active (High)', 'impact': 85 if user_input['activity'] == 0 else (45 if user_input['activity'] == 1 else 12)}
        ]
        factors = sorted(factors, key=lambda x: x['impact'], reverse=True)

        action_plan = []
        if user_input['bp'] > 130: action_plan.append("🩺 BP High hai: Sodium (namak) din mein 5g se kam lein aur stress manage karein.")
        if user_input['cholesterol'] > 200: action_plan.append("🥑 Cholesterol Control: Fried food band karein aur soluble fiber (oats, fruits) badhayein.")
        if user_input['bmi'] > 25: action_plan.append("⚖️ Weight Management: BMI normal (24.0) ke paas laane se cardiac load kam hoga.")
        if user_input['smoking'] == 1: action_plan.append("🚭 Quit Smoking: Smoking chhodne se 1 saal mein heart disease risk 50% ghat jata hai.")
        if user_input['activity'] < 2: action_plan.append("🏃‍♂️ Cardio Routine: Hafte mein 5 din kam se kam 30 minute brisk walking karein.")
        if not action_plan: action_plan.append("✅ Keep It Up: Aapke sabhi major lifestyle indicators bilkul sahi track par hain!")

        result = {
            'patient_name': patient_name,
            'user_input': user_input,
            'percentage': risk_percentage,
            'level': risk_level,
            'badge_class': badge_class,
            'advice': advice,
            'heart_age': heart_age,
            'actual_age': user_input['age'],
            'age_diff': age_diff,
            'optimized_risk': optimized_risk,
            'risk_drop': risk_drop,
            'factors': factors,
            'action_plan': action_plan
        }

    return render_template('index.html', result=result)

# ---------------------------------------------------------
# PAGE 3: PANDAS DATASET & EDA ANALYTICS
# ---------------------------------------------------------
@app.route('/analytics')
def analytics():
    # Group comparisons using Pandas
    healthy_grp = dataset_df[dataset_df['target'] == 0].mean().round(1).to_dict()
    risk_grp = dataset_df[dataset_df['target'] == 1].mean().round(1).to_dict()

    # Feature Importances from Random Forest
    feature_names = ['Age', 'Gender', 'Blood Pressure', 'Cholesterol', 'Heart Rate', 'Blood Sugar', 'BMI', 'Smoking', 'Physical Activity']
    importances = ml_model.feature_importances_
    feat_imp = sorted(
        [{'name': n, 'weight': round(w * 100, 1)} for n, w in zip(feature_names, importances)],
        key=lambda x: x['weight'], reverse=True
    )

    # Age group risk breakdown using Pandas cut
    temp_df = dataset_df.copy()
    temp_df['age_group'] = pd.cut(temp_df['age'], bins=[20, 35, 50, 65, 85], labels=['25-35 Yrs', '36-50 Yrs', '51-65 Yrs', '66+ Yrs'])
    age_stats = temp_df.groupby('age_group', observed=False)['target'].mean().mul(100).round(1).to_dict()

    sample_rows = dataset_df.head(8).to_dict(orient='records')

    return render_template(
        'analytics.html',
        healthy=healthy_grp,
        risk=risk_grp,
        feat_imp=feat_imp,
        age_stats=age_stats,
        sample_rows=sample_rows,
        total_rows=len(dataset_df),
        accuracy=model_accuracy
    )

# ---------------------------------------------------------
# PAGE 4: BATCH CSV HOSPITAL SCREENER
# ---------------------------------------------------------
@app.route('/batch', methods=['GET', 'POST'])
def batch():
    batch_results = None
    summary = None
    error = None

    if request.method == 'POST':
        file = request.files.get('csv_file')
        if not file or file.filename == '':
            error = "Kripya ek valid CSV file select karein."
        else:
            try:
                df_upload = pd.read_csv(file)
                required_cols = ['age', 'gender', 'bp', 'cholesterol', 'heart_rate', 'blood_sugar', 'bmi', 'smoking', 'activity']
                if not all(col in df_upload.columns for col in required_cols):
                    error = f"CSV mein yeh columns hone zaroori hain: {', '.join(required_cols)}"
                else:
                    X_batch = df_upload[required_cols]
                    probs = ml_model.predict_proba(X_batch)[:, 1]
                    df_upload['risk_pct'] = np.round(probs * 100, 1)
                    df_upload['status'] = np.where(df_upload['risk_pct'] >= 65, 'High Risk',
                                          np.where(df_upload['risk_pct'] >= 35, 'Moderate Risk', 'Low Risk'))
                    
                    if 'name' not in df_upload.columns:
                        df_upload['name'] = [f"Patient #{i+1}" for i in range(len(df_upload))]

                    batch_results = df_upload.to_dict(orient='records')
                    summary = {
                        'total': len(df_upload),
                        'high': int((df_upload['status'] == 'High Risk').sum()),
                        'moderate': int((df_upload['status'] == 'Moderate Risk').sum()),
                        'low': int((df_upload['status'] == 'Low Risk').sum())
                    }
            except Exception as e:
                error = f"File process karne mein error: {str(e)}"

    return render_template('batch.html', batch_results=batch_results, summary=summary, error=error)

@app.route('/download_sample_csv')
def download_sample_csv():
    sample_csv = (
        "name,age,gender,bp,cholesterol,heart_rate,blood_sugar,bmi,smoking,activity\n"
        "Rajesh Sharma,54,1,158,260,88,145,30.2,1,0\n"
        "Priya Verma,32,0,114,175,72,88,21.8,0,2\n"
        "Amit Patel,47,1,138,225,82,118,27.4,0,1\n"
        "Sunita Nair,61,0,162,275,92,160,31.5,0,0\n"
        "Vikram Singh,29,1,118,165,66,85,22.5,0,2\n"
    )
    return Response(
        sample_csv,
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=sample_patients.csv"}
    )

# ---------------------------------------------------------
# PAGE 5: PATIENT SCREENING HISTORY LOGS
# ---------------------------------------------------------
@app.route('/history')
def history():
    records = []
    stats = {'total': 0, 'high_risk': 0, 'avg_age': 0}
    if os.path.exists(HISTORY_FILE):
        df_hist = pd.read_csv(HISTORY_FILE)
        if not df_hist.empty:
            records = df_hist.iloc[::-1].to_dict(orient='records')
            stats = {
                'total': len(df_hist),
                'high_risk': int((df_hist['risk_level'] == 'High Risk').sum()),
                'avg_age': round(df_hist['age'].mean(), 1)
            }
    return render_template('history.html', records=records, stats=stats)

@app.route('/clear_history', methods=['POST'])
def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    return redirect(url_for('history'))

# ---------------------------------------------------------
# PAGE 6: CLINICAL CARE GUIDE & PROJECT TEAM
# ---------------------------------------------------------
@app.route('/guide')
def guide():
    return render_template('guide.html')

# ---------------------------------------------------------
# PAGE 7: DOCTOR RECOMMENDATION PORTAL (PANDAS DIRECTORY)
# ---------------------------------------------------------
doctors_df = pd.DataFrame([
    {
        'id': 1, 'name': 'Dr. Arvind Mehta', 'specialty': 'Interventional Cardiologist',
        'hospital': 'Eternal Heart Care Centre, Jaipur', 'experience': '18 Years',
        'rating': 4.9, 'fee': '₹800', 'mode': 'In-Clinic & Video',
        'best_for': 'High Risk'
    },
    {
        'id': 2, 'name': 'Dr. Priya Rathore', 'specialty': 'Preventive Cardiologist',
        'hospital': 'Fortis Escorts Hospital, Jaipur', 'experience': '12 Years',
        'rating': 4.8, 'fee': '₹700', 'mode': 'In-Clinic & Video',
        'best_for': 'Moderate Risk'
    },
    {
        'id': 3, 'name': 'Dr. Rajeshwar Sharma', 'specialty': 'Diabetologist & Metabolic Specialist',
        'hospital': 'SMS Medical & Heart Clinic, Jaipur', 'experience': '15 Years',
        'rating': 4.7, 'fee': '₹600', 'mode': 'Video Consult',
        'best_for': 'High Sugar'
    },
    {
        'id': 4, 'name': 'Dr. Neha Jain', 'specialty': 'General Physician & Lifestyle Medicine',
        'hospital': 'Manipal Hospital, Jaipur', 'experience': '9 Years',
        'rating': 4.8, 'fee': '₹500', 'mode': 'In-Clinic & Video',
        'best_for': 'Low Risk'
    },
    {
        'id': 5, 'name': 'Dr. Vikramaditya Singh', 'specialty': 'Senior Cardiologist',
        'hospital': 'Narayana Multispeciality Hospital, Jaipur', 'experience': '21 Years',
        'rating': 4.9, 'fee': '₹900', 'mode': 'In-Clinic Only',
        'best_for': 'High Risk'
    }
])

@app.route('/doctors', methods=['GET', 'POST'])
def doctors():
    selected_specialty = request.args.get('specialty', 'All')
    selected_risk = request.args.get('risk', 'All')
    booking_msg = None

    if request.method == 'POST':
        doc_name = request.form.get('doctor_name')
        pat_name = request.form.get('patient_name')
        pref_date = request.form.get('pref_date')
        booking_msg = f"Appointment request confirmed for {pat_name} with {doc_name} on {pref_date} (Demo Confirmation)."

    filtered_df = doctors_df.copy()
    if selected_specialty != 'All':
        filtered_df = filtered_df[filtered_df['specialty'].str.contains(selected_specialty, case=False)]
    if selected_risk != 'All':
        filtered_df = filtered_df[filtered_df['best_for'] == selected_risk]

    specialties = ['All', 'Cardiologist', 'Diabetologist', 'General Physician']
    return render_template(
        'doctors.html',
        doctors=filtered_df.to_dict(orient='records'),
        specialties=specialties,
        selected_specialty=selected_specialty,
        selected_risk=selected_risk,
        booking_msg=booking_msg
    )
if __name__ == '__main__':
    app.run(debug=True)
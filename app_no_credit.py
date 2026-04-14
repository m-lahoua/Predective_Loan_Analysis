from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Charger le modele
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'loan_model.joblib')
data = joblib.load(MODEL_PATH)
model = data['model']
le_dict = data['label_encoders']
feature_columns = data['feature_columns']

@app.route('/')
def index():
    return render_template('index_no_credit.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        form = request.json

        # Construire le vecteur de features dans le bon ordre
        features = {}

        # Encoder les variables categoriques
        cat_mappings = {
            'Gender': form['gender'],
            'Married': form['married'],
            'Dependents': form['dependents'],
            'Education': form['education'],
            'Self_Employed': form['self_employed'],
            'Property_Area': form['property_area']
        }

        for col, val in cat_mappings.items():
            le = le_dict[col]
            features[col] = le.transform([val])[0]

        # Variables numeriques
        features['ApplicantIncome'] = float(form['applicant_income'])
        features['CoapplicantIncome'] = float(form['coapplicant_income'])
        features['LoanAmount'] = float(form['loan_amount'])
        features['Loan_Amount_Term'] = float(form['loan_amount_term'])
        # Credit_History n'est plus demande a l'utilisateur, on met 1 par defaut
        features['Credit_History'] = 1.0

        # Creer le tableau dans le bon ordre
        X = np.array([[features[col] for col in feature_columns]])

        # Prediction
        prediction = model.predict(X)[0]
        proba = model.predict_proba(X)[0]

        result = {
            'eligible': bool(prediction == 1),
            'confidence': round(float(max(proba)) * 100, 1),
            'proba_approved': round(float(proba[1]) * 100, 1),
            'proba_rejected': round(float(proba[0]) * 100, 1)
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5001)

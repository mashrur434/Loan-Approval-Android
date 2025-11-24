from flask import Flask, render_template, request,jsonify
import pandas as pd
import pickle
from custom_model import ThresholdedPipeline
import sys
import os

import numpy as np


sys.modules['__main__'].ThresholdedPipeline = ThresholdedPipeline

app = Flask(__name__)
data=pd.read_csv('Cleaned_data.csv')



# Load your trained model
model = pickle.load(open('RFModel.pkl', 'rb'))



@app.route('/')
def home():
     educations = sorted(data['person_education'].unique())
     homes=sorted(data['person_home_ownership'].unique())
     intents=sorted(data['loan_intent'].unique())
    
     return jsonify({
        "message": "API is running",
        "educations": educations,
        "homes": homes,
        "intents": intents
    })
    
    


       
@app.route('/predict', methods=['POST'])
def predict():
    try:
       
       data = request.json
       Age = float(data.get('Age'))
       gender = data.get('gender')
       educations = data.get('educations')
       Income = float(data.get('Income'))
       experiance= float(data.get('experiance'))
       homes = data.get('homes')
       amount =float(data.get('amount'))
       intents =data.get('intents')
       interest = float(data.get('interest'))
       percent = float(data.get('percent'))
       Cred = float(data.get('Cred'))
       Credit = float(data.get('Credit'))
       Default=data.get('Default')
       
       
       
       
       
       
       

       

       

       features = pd.DataFrame([[Age,
             gender,educations, Income, experiance,homes,amount,intents,
              interest,percent,Cred,Credit,Default
            ]], columns=[
            'person_age','person_gender', 'person_education', 'person_income', 'person_emp_exp',
             'person_home_ownership','loan_amnt','loan_intent','loan_int_rate',
             'loan_percent_income','cb_person_cred_hist_length','credit_score',
             'previous_loan_defaults_on_file'
              ]) 

       threshold = 0.6
       probability = model.predict_proba(features)[0][1]

       prediction_raw = 1 if probability > threshold else 0

       
# ✅ Do NOT encode manually
       
        # ✅ Let model pipeline handle encoding
       


        # Convert prediction to readable result
       result = {
    "prediction_raw": prediction_raw,
    "probability": probability,
    "prediction_text": "✅ Clear.Okay to Give loan" if prediction_raw == 0 
                       else "Fraud.Dont give Loan"}

       return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400
    
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)

       
       

















       


if __name__ == '__main__':
    app.run(debug=True)

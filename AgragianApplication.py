from flask import Flask, request, render_template
import pickle
import numpy as np

model=pickle.load(open('ridge.pkl', 'rb'))
scaler=pickle.load(open('scaler.pkl', 'rb'))

app=Flask(__name__)
@app.route("/")
def home():
    return render_template('home.html')

@app.route('/prediction',methods=['POST'])
def prediction():
    Temperature = float(request.form.get('Temperature'))
    RH = float(request.form.get('RH'))
    Ws = float(request.form.get('Ws'))
    Rain = float(request.form.get('Rain'))
    FFMC = float(request.form.get('FFMC'))
    DMC = float(request.form.get('DMC'))
    DC = float(request.form.get('DC'))
    ISI = float(request.form.get('ISI'))
    BUI = float(request.form.get('BUI'))

    data = np.array([[
        Temperature,
        RH,
        Ws,
        Rain,
        FFMC,
        DMC,
        DC,
        ISI,
        BUI,

    ]])

    scaled_data=scaler.transform(data)
    prediction=model.predict(scaled_data)
    result=round(prediction[0],3)
    return render_template('home.html',
                           result=result)
if __name__=='__main__':
    app.run(debug=True)
from sklearn.linear_model import LinearRegression
from  sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt

data =pd.read_csv(r"C:\Users\shiva\OneDrive\Desktop\Pythan+project\Machine_Learning\Ml_project1\Students Performance Dataset.csv")

# input or output
X =data[["Study_Hours_per_Week"]]
y = data["Final_Score"]

# train model
model = LinearRegression()
model.fit(X,y)
predicted_score = model.predict(X)

# valid regrassion matrics
mae =mean_absolute_error(y,predicted_score)
mse =mean_squared_error(y,predicted_score)
rmse =np.sqrt(mse)
r2 = r2_score(y,predicted_score)

# show result
"""
3.124556
round(3.124556,2)
3.12
"""

print("MEAN ABSOLUTE ERROR (MAE):",round(mae,2))
print("MEAN SQUARED ERROR (MSE):",round(mse,2))
print("ROOT MEAN SQUARED ERROR (RMSE):",round(rmse,2))
print("R^2 score(Model Accurcy):" ,round(r2,4))   # closer to 1 its batter

# histogram
plt.figure(figsize=(10,6))   # 10 width,6 height 
plt.hist(data["Final_Score"],bins =30,color="skyblue",edgecolor ="black")
plt.title("Distribution Of Final Exam Score ")
plt.xlabel("Final Exam Score")
plt.ylabel("Number of student ")
plt.grid(True)
plt.show()

#scatter plot + regration line
plt.figure(figsize=(10,6))   # 10 width,6 height 
plt.scatter(X,y,color="yellow",label ="Actual Score")
plt.plot(X,predicted_score,color="red",label ="Predicted Score (Regration Line) ")
plt.title("MODEL PREDICTION VS ACTUAL SCORE ")
plt.xlabel("Study Hours per Week ")
plt.ylabel("Final Output")
plt.grid(True)
plt.show()

new_hours = 9
predicted_new_score =model.predict([[new_hours]])
print(f"Predicted Final Score For{new_hours} Hours is {predicted_new_score} score")
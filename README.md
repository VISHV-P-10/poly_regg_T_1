from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


# training loop formation
for i in range(1,8):
  poly=PolynomialFeatures(i)
  x_poly=poly.fit_transform(X)
  scaler = StandardScaler()
  scaler.fit(x_poly)
  x_poly_stnd = scaler.transform(x_poly)
  model = LinearRegression()
  model.fit(x_poly_stnd,Y)
  output =  model.predict(x_poly_stnd)
  fig=plt.figure()
  plt.scatter(X,output,label = "predict")
  plt.scatter(X,Y,label = "given")
  plt.show()
     

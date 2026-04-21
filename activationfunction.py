# Generated from: activationfunction.ipynb
# Converted at: 2026-04-21T06:21:13.811Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# 


# Import important libraries
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import math


# ### Defining and Plotting various activation functions




# 2. Linear Activation Function
def linear(x):
    return x

x = np.linspace(-10,10)
plt.plot(x,linear(x))
plt.axis('tight')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Linear Activation Function')
plt.show()

# 3. Sigmoid Activation Function
def sigmoid(x):
    return 1/(1+np.exp(-x))

x = np.linspace(-10,10)
plt.plot(x,sigmoid(x))
plt.axis('tight')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Sigmoid Activation Function')
plt.show()

# 4. Tanh Activation Function
def tanh(x):
    return (np.exp(x)-np.exp(-x))/(np.exp(x)+np.exp(-x))
    # return np.tanh(x)

x = np.linspace(-10,10)
plt.plot(x,tanh(x))
plt.axis('tight')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Tanh Activation Function')
plt.show()

# 5. ReLU Activation Function
def ReLU(x):
    return [max(0,value) for value in x]

x = np.linspace(-10,10)
plt.plot(x,ReLU(x))
plt.axis('tight')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('ReLU Activation Function')
plt.show()

# 6. Leaky ReLU Activation Function
def leakyReLU(x):
    return [max(0.1*i,i) for i in x]

x = np.linspace(-10,10)
plt.plot(x,leakyReLU(x))
plt.axis('tight')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Leaky ReLU Activation Function')
plt.show()

# 7. Softmax Activation Function
def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

x = np.linspace(-10,10)
plt.plot(x,softmax(x))
plt.axis('tight')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Softmax Activation Function')
plt.show()

# ### Initialize neural network parameters and define model hyperparameters


def initialiseNetwork(num_features):
    W = np.zeros((num_features, 1))
    b = 0
    parameters = {"W": W, "b": b}
    return parameters

# ### Define Forward Propagation


def forwardPropagation(X, Y, parameters):
    W = parameters["W"]
    b = parameters["b"]
    Z = np.dot(W.T,X) + b
    A = sigmoid(Z)
    return A

def cost(A, Y, num_samples):
    cost = -1/num_samples *np.sum(Y*np.log(A) + (1-Y)*(np.log(1-A)))
    return cost

# ### Define Backward Propagation


def backPropagration(X, Y, A, num_samples):
    dZ =   A - Y
    dW =  (np.dot(X,dZ.T))/num_samples                      #(X dot_product dZ.T)/num_samples
    db =    np.sum(dZ)/num_samples                          #sum(dZ)/num_samples
    return dW, db

# ### Update weight and bias parameters


def updateParameters(parameters, dW, db, learning_rate):
    W =  parameters["W"] - (learning_rate * dW)
    b =  parameters["b"] - (learning_rate * db)
    return {"W": W, "b": b}

# ### Train the learning model


def model(X, Y, num_iter, learning_rate):
    num_features = X.shape[0]
    num_samples = X.shape[1]
    parameters = initialiseNetwork(num_features)                              #call initialiseNetwork()
    for i in range(num_iter):
      A = forwardPropagation(X, Y, parameters)                                # calculate final output A from forwardPropagation()
      if(i%100 == 0):
          print("cost after {} iteration: {}".format(i, cost(A, Y, num_samples)))
      dW, db = backPropagration(X, Y, A, num_samples)                         # calculate  derivatives from backpropagation
      parameters = updateParameters(parameters, dW, db, learning_rate)        # update parameters
    return parameters



def predict(W, b, X):
    Z = np.dot(W.T,X) + b
    Y = np.array([1 if y > 0.5 else 0 for y in sigmoid(Z[0])]).reshape(1,len(Z[0]))
    return Y

from sklearn.model_selection import train_test_split

(X_cancer, y_cancer) = load_breast_cancer(return_X_y = True)
X_train, X_test, y_train, y_test = train_test_split(X_cancer, y_cancer,random_state = 25)

def normalize(data):
    col_max = np.max(data, axis = 0)
    col_min = np.min(data, axis = 0)
    return np.divide(data - col_min, col_max - col_min)

X_train_n = normalize(X_train)
X_test_n = normalize(X_test)

X_trainT = X_train_n.T
X_testT = X_test_n.T
y_trainT = y_train.reshape(1,X_train_n.T.shape[1])
y_testT =  y_test.reshape(1,X_testT.shape[1])

#call the model() function with parametrs mentioned in the above cell
parameters = model(X_trainT, y_trainT, 4000, 0.75)

parameters

# ### Test the model performance


yPredTrain = predict(parameters['W'], parameters['b'], X_trainT )   # pass weigths and bias from parameters dictionary and X_trainT as input to the function
yPredTest = predict(parameters['W'], parameters['b'], X_testT)    # pass the same parameters but X_testT as input data

accuracy_train = 100 - np.mean(np.abs(yPredTrain - y_trainT)) * 100
accuracy_test = 100 - np.mean(np.abs(yPredTest - y_testT)) * 100
print("train accuracy: {} %".format(accuracy_train))
print("test accuracy: {} %".format(accuracy_test))
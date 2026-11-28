import numpy as np

eps = 0.001

class neural_Network:


    def __init__(self, lr):

        self.weights = np.random.uniform(-1, 1, 3)
        self.bias = 0
        self.lr = lr

    def sigmoid_func(self,x):

        return 1/(1+np.exp(-x))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward_pass(self,input):

        y = np.dot(input,self.weights) + self.bias
        y = self.sigmoid_func(y)
        return y

    def learning(self,x_data,y_data,steps):

        for i in range(steps):

            output = self.forward_pass(x_data)
            error = y_data - output
            if np.mean(np.abs(error)) < eps:
                return
            
            correction =  np.dot(x_data.T, error * self.sigmoid_derivative(output))

            self.weights +=self.lr*correction


if __name__ == "__main__":
    X = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 0],[0, 1, 1]])
    y = np.array([0, 1, 1, 1])

    nn =  neural_Network(lr=0.1)
    nn.learning(X, y, steps=10000)

    print("Predictions:", np.round(nn.forward_pass(X), 3).tolist(), '\nTrain_data:', y)



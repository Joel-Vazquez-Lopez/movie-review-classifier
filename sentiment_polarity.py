"""
classification pipeline for a binary sentiment classification task: positive vs nagative movie reviews.



"""

# This needs to be implemented the first time in order to have the dataset available for our analysis.

import os

# import tarfile

from urllib.request import urlretrieve

import numpy as np

import matplotlib.pyplot as plt

from nltk.tokenize import word_tokenize


""""
url = '''http://www.cs.cornell.edu/people/pabo/movie-review-data/review_polarity.tar.gz'''
if not os.path.exists(url.split("/")[-1]):
  urlretrieve(url, url.split("/")[-1])
  print("Downloaded", url)
  with tarfile.open('review_polarity.tar.gz', 'r:gz') as tar:
    tar.extractall()
  print("Extracted archive")

"""

# Here the values will go from the data that we have
x,y = [], []  

# The normal pathway was not working properly. 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# dataset paths
path1 = os.path.join(BASE_DIR, "txt_sentoken", "neg")
path2 = os.path.join(BASE_DIR, "txt_sentoken", "pos")


# The first time we will get negative reviews
for file in os.listdir(path1): 
    full_path1 = os.path.join(path1, file)
    with open(full_path1, "r") as f:
        text = f.read()
        x.append(text)
        y.append(-1)
    

# The second loop will get the positive reviews
for file in os.listdir(path2):
    full_path2 = os.path.join(path2, file)
    with open(full_path2 ,"r") as f:
        text = f.read()
        x.append(text)
        y.append(1)



x = np.array(x)
y = np.array(y)



# we need to do the randomization so we dont have first my negative reviews and then the positive, otherwise we would have overcompensation in training / test data
idx = np.arange(len(x))
np.random.shuffle(idx)

x = x[idx]
y = y[idx]


assert np.all([isinstance(i, str) for i in x])
assert len(x) == y.shape[0]
assert len(np.unique(y))==2
assert y.min() == -1
assert y.max() == 1

# Here is where we split our data into training and test sets, dividing at 80 percent of the data for training and 20 percent for testing. that is done by the 0.8 
split_point = int(len(x)*0.8)

X_train = x[:split_point]
X_test = x[split_point:]
y_train = y[:split_point]
y_test = y[split_point:]

"""
the other way to approach this would be to do the numbers dilimitations. Here we know the amount of data that we have so we can do the separation, the other system would always work 

X_train = x[:800]
X_test = x[800:] 
y_train = y[:800]
y_test = y[800:]

"""

assert len(y_train)+len(y_test) == len(y)
assert len(y_test) > 10


# I will prepare the whole items needed for the vectorization of the reviews into this class, as we will use a Bag of words

class BoW:
    def __init__(self):
        self.dic = {}

    #for the sake of simplicity we will use the simpler and friendly .split() /// we can do the same with tokens = word.tokenize(text.lower())
    
    def tokenization(self, text): 
        tokens = text.lower().split()
        return tokens

    # we will add the words to a dictionary and tokenize it , this is basically: vectorizer.fit(X_train) - but in the non sklearn way
    
    def data(self,texts):
        for text in texts:
            text = self.tokenization(text)
            for word in text:
                if word not in self.dic:
                    self.dic[word] = len(self.dic)

    
    def feature_extraction(self, texts):
        
        matrix_space = []


        # I mistakenly did the len of texts, which doesnt make sense as the 0 space we want is from the dictionary we had created.. 
        for text in texts:
            text = self.tokenization(text)
            vector = np.zeros(len(self.dic))
            for word in text: 
                if word in self.dic:
                    vector[self.dic[word]] = 1
            matrix_space.append(vector)
        
        # Hints: Implementing X as a NumPy array (not as a list) will make your life easier in the coming parts. If you want efficient vector operations, look into SciPy sparse matrices.
        matrix = np.array(matrix_space)
        return matrix


# we are creating the space, that we will use later to do our matrix for the ML 

bow = BoW()
bow.data(X_train)
X_train_bow = bow.feature_extraction(X_train)
X_test_bow = bow.feature_extraction(X_test)

# here we will deal with parts 3 and 4 

class SentimentPolarity:
    
     # Here i took the values provided in the assignment
    def __init__(self, X_train_bow, learning_rate , regularization):
        
        #This is the words amount in the vocabulary , we are getting the columns, this represents the x in the equation 
        self.features = X_train_bow.shape[1]
        
        #we also get the numbers of reviews in the rows, as we will need it for the loss function 
        
        self.reviews = X_train_bow.shape[0]

        # the +1 is needed because of the pseudo input 1 
        self.w = np.zeros(self.features + 1) 



        self.learning_rate = learning_rate 
        self.regularization = regularization
        
 

    """
    I had to check what was the meaning of the terms defined in part 3 in order to proceed with the exercise, as i was a little bit confused. 

    predic / our boundary  - Hyperplane model
    loss - Objective function
    fit - Gradient descent
    
    """
    
    def predict(self, X):
        total = 0
        X_bias = np.append(X, 1) 

        # Here I took by inspiration the structure of for i in range(X.shape[0]) to get all the items, self.feature performs in that way 
        # in x we will pass each review and see if its possitive or negative.  
        
        for i in range(len(self.w)):
            total += self.w[i] * X_bias[i]
        return total 


    def loss(self,X,y):
        total = 0
      
        
        # first i tried self.features, but i need to loop through the reviews. which is x[0], the words is x[1]

        for i in range(self.reviews):
            total += max(0,1 - y[i] * self.predict(X[i]))
        
        # This is the first part of the equation, we loop though the weights to get the abosulte value - i needed to check how to get the abosulte value

        for j in range(len(self.w)):
            total += self.regularization * abs(self.w[j])
        
        return total / self.reviews
            

    def gradient_descent(self, X, y):
        gradient = np.zeros(self.features + 1) 
       

        for i in range(len(X)):
            X_bias = np.append(X[i], 1)
            if y[i] * self.predict(X[i]) >= 1:
                gradient += 0
            else:
                gradient += - y[i] * X_bias
        gradient = gradient / len(X)
        gradient += self.regularization * np.sign(self.w) 
        return gradient 
    
                 
    def fit(self, X, y): 
        counter = 0 
        loop = 0
        best_loss = self.loss(X,y)
        best_w = self.w.copy()

        while counter < 5:
            loop += 1

            self.w -= self.gradient_descent(X,y) * self.learning_rate
            current_loss = self.loss(X,y)  

            print(f"Iteration {loop}")
            print(f"Avg. loss: {current_loss:.6f}")

            if current_loss <= best_loss - 0.001:
                best_loss = current_loss
                best_w = self.w.copy()
                counter = 0
            else: 
                counter += 1

        self.w = best_w

        
            
    def predict_label(self, X):
        if self.predict(X) >= 0:
            return 1
        else:
            return -1 



    def accuracy(self,X, y):
    # test_accuracy = np.sum(model.predict(X_test)==y_test)/len(y_test)
        counter = 0 
        
        for i in range(len(y)):
            if self.predict_label(X[i]) == y[i]:
                counter += 1
        
        test_accuracy = counter / len(y)
        print(f"Acurracy: {test_accuracy}") 

        

# Set hyperparameters, so we can adjust it later 
regularization = 0.001 
learning_rate =  0.1

# Create the untrained classifier
model = SentimentPolarity(
    X_train_bow,
    learning_rate =learning_rate,
    regularization = regularization)

# Train the classifier
model.fit(X_train_bow, y_train)

# call to get the accuracy 
model.accuracy(X_test_bow,y_test)




omega = model.w

plt.figure(figsize=(20, 3))
plt.plot(omega[1:])
plt.xlabel("Value")
plt.ylabel("Weights")
plt.show()
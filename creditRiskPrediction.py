import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score

#%matplotlib inline
df=pd.read_csv("D:/Project/dataset/Credit Risk Analysis for extending Bank Loans/bankloans.csv")
#print(df.head())

#rint(df.isnull().sum())
#print(df.value_counts())

df=df.dropna()
print(df.head())

#print("is NUll", df.isnull().sum())
#print(df.value_counts())

fig,ax=plt.subplots(figsize=(20,10))
sns.lineplot(x='age',y='income', data=df,ax=ax)
plt.show()
fig,ax=plt.subplots(figsize=(20,10))
sns.lineplot(x='age',y='debtinc',data=df,ax=ax)
plt.show()

df[['default']].value_counts()

x=df.drop(['default'],axis=1)


y=df['default']
y = df[['default']].values.ravel()
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=42)

sc=StandardScaler()
xtrain=sc.fit_transform(xtrain)
xtest=sc.fit_transform(xtest)

#vISUALIZE USING RandomForestClassifier

rfc= RandomForestClassifier(n_estimators=200)
rfc.fit(xtrain,ytrain)

print("RFC SCore", rfc.score(xtest,ytest))

rfc2= cross_val_score(estimator=rfc, X=xtrain,y=ytrain, cv=10)
print("RFC MEan",rfc2.mean())

#Visualize using SVM

s=SVC()
s.fit(xtrain,ytrain)
print("SVM",s.score(xtest,ytest))

model=GridSearchCV(s, {
    'C':[0.1,0.2,0.4,0.8,1.2,1.8,4,7],
    'gamma':[0.1,0.4,0.8,1.0,2.0,3.0],
    'kernel':['rbf','linear']
    },scoring='accuracy',cv=10)

model.fit(xtrain,ytrain)
model.best_params_
model2=SVC(C=0.1,gamma=0.1,kernel='linear')
model2.fit(xtrain,ytrain)
print(model2.score(xtest,ytest))


#logistic Regression

l=LogisticRegression()
l.fit(xtrain,ytrain)
print(l.score(xtest,ytest))

#Heat Map
y=l.predict(xtest)
c=confusion_matrix(ytest, y)
fig,ax=plt.subplots(figsize=(20,10))
sns.heatmap(c, ax=ax)
plt.show()




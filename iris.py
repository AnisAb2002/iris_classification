import pandas as p
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

#--------------------------- Partie 1 : --------------------------------------
#-----------------------------------------------------------------------------

iris = p.read_csv('c:/Users/Anis Ab/Desktop/L3/S6/IA/TP/TP 02/Iris.csv')   #iris reçoit les données enregistrées dans le fichier Iris.csv grace à read_csv

print("------  Les 5 premieres lignes du fichier Iris")
print(iris.head())    #head sert à lire les 5 premières lignes puis on les affiche avec print


x = iris.iloc[:, 1:-1]  # on prend les colonnes à part la dernière sans la colonne ID
print("------  Les 5 premieres lignes de x :")
print(x.head())


y = iris.iloc[:, -1]   # on prend la dernière colonne
print("------  Les 5 premieres lignes de y :")
print(y.head())


#   ------------------------ Partie 2 : --------------------------------------
#-----------------------------------------------------------------------------

plt.scatter(iris['SepalLengthCm'], iris['PetalLengthCm'], c=iris['Species'].astype('category').cat.codes)
plt.xlabel("Longueur des sépales")
plt.ylabel("Longueur des pétales")
plt.title("Visualiser les données des fleurs selon la longueur des sépales et des pétales")
plt.colorbar()
plt.show()


#--------------------------- Partie 3 : --------------------------------------
#-----------------------------------------------------------------------------

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=1)   # Division des données

print("X_train.shape: ", x_train.shape)
print("X_test.shape : ", x_test.shape)
print("y_train.shape:", y_train.shape)
print("y_test.shape:", y_test.shape)

model1 = KNeighborsClassifier(n_neighbors=3)  #initialisation

model1.fit(x_train, y_train)     # entrainement

y_pred = model1.predict(x_test)  # faire une prédiction sur les données

exactitude1 = metrics.accuracy_score(y_test, y_pred)# estimer l'accuracy
print("exactitude1 = ", exactitude1) # affiche Accuracy


#exemple de nv jeu
sample = p.DataFrame([[5, 5, 3, 2], [2, 4, 3, 5]], columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])

# Prédire l'espèce
prediction = model1.predict(sample)

# Afficher la prédiction
print("prédiction de Sample : ", prediction)



#---------------------------- Partie 4 - Devoir --------------------------
#-------------------------------------------------------------------------

model2 = SVC() #initialisation de l'estimateur

model2.fit(x_train,y_train) #entrainement 

y_predict = model2.predict(x_test) # faire une prédiction sur les données
exactitude2 = metrics.accuracy_score(y_test, y_predict) # estimer l’accuracy
print("exactitude2 = ", exactitude2) # affiche Accuracy

print("---------  Comparaison : -------------")

print("exactitude1 = ", exactitude1, " ----------  exactitude2 = ",exactitude2 )
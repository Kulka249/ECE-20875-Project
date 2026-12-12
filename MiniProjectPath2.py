import pandas
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

dataset_2 = pandas.read_csv('nyc_bicycle_counts_2016.csv')

dataset_2['Brooklyn Bridge'] = pandas.to_numeric(dataset_2['Brooklyn Bridge'].replace(',', '', regex=True))
dataset_2['Manhattan Bridge'] = pandas.to_numeric(dataset_2['Manhattan Bridge'].replace(',', '', regex=True))
dataset_2['Queensboro Bridge'] = pandas.to_numeric(dataset_2['Queensboro Bridge'].replace(',', '', regex=True))
dataset_2['Williamsburg Bridge'] = pandas.to_numeric(dataset_2['Williamsburg Bridge'].replace(',', '', regex=True))
dataset_2['Total'] = pandas.to_numeric(dataset_2['Total'].replace(',', '', regex=True))

bridges = ['Brooklyn Bridge', 'Manhattan Bridge','Queensboro Bridge', 'Williamsburg Bridge']
days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# splitting the dataset into training and testing data
train, test = train_test_split(dataset_2, test_size=0.25, random_state=42)

# Question 1

print('\nQUESTION 1')

best_error = float('inf')

plt.figure()

colours = ['#A78BFA', '#FFB580', '#72D6A0', '#F48FA7']

# finding the combination of three bridges with the lowest error
for skipped in bridges:

    selected = [bridge for bridge in bridges if bridge != skipped]

    xtrain = train[selected]
    ytrain = train['Total']

    xtest = test[selected]
    ytest = test['Total']

    model = LinearRegression()

    model.fit(xtrain, ytrain)
    pred = model.predict(xtest)

    print('\nSkipped bridge:', skipped)
    print('Selected bridges:', selected)
    print('MSE:', mean_squared_error(ytest, pred))
    print('RMSE:', np.sqrt(mean_squared_error(ytest, pred)))
    print('R2:', r2_score(ytest, pred))

    rmse = np.sqrt(mean_squared_error(ytest, pred))
    if rmse < best_error:
        best_error = rmse
        best_bridges = selected

    plt.scatter(ytest, pred, color=colours[bridges.index(skipped)], label='Without ' + skipped, alpha=0.65)

print('\nBest bridges:', best_bridges)
print('Lowest RMSE:', best_error)

# plotting the actual and predicted traffic for each bridge combination
minimum = ytest.min()
maximum = ytest.max()

plt.plot([minimum, maximum], [minimum, maximum], '--', color='#555555', label='Perfect prediction')

plt.xlabel('Actual bicycle count')
plt.ylabel('Predicted bicycle count')
plt.title('Actual vs Predicted Traffic for Bridge Combinations')
plt.legend()

plt.tight_layout()
plt.savefig('bridge_prediction.png')

# Question 2

print('\nQUESTION 2')

# using linear regression to predict traffic based on weather
weather = ['High Temp', 'Low Temp', 'Precipitation']

xtrain = train[weather]
ytrain = train['Total']

xtest = test[weather]
ytest = test['Total']

model = LinearRegression()

model.fit(xtrain, ytrain)

pred = model.predict(xtest)

print('MSE:', mean_squared_error(ytest, pred))
print('RMSE:', np.sqrt(mean_squared_error(ytest, pred)))
print('R2:', r2_score(ytest, pred))
print('Coefficients:', model.coef_)
print('Intercept:', model.intercept_)

average_traffic = ytrain.mean()

print('Base RMSE:', np.sqrt(mean_squared_error(ytest, np.full(len(ytest), average_traffic))))

# plotting the actual traffic against the predicted traffic
plt.figure()

plt.scatter(ytest, pred, color='#A78BFA')

minimum = min(ytest.min(), pred.min())
maximum = max(ytest.max(), pred.max())

plt.plot([minimum, maximum], [minimum, maximum], '--', color='#C76585')

plt.xlabel('Actual bicycle count')
plt.ylabel('Predicted bicycle count')
plt.title('Actual vs Predicted Bicycle Traffic')

plt.tight_layout()
plt.savefig('weather_prediction.png')


# Question 3
print('\nQUESTION 3')
# calculating the average traffic for each day of the week
averages = dataset_2.groupby('Day')[bridges + ['Total']].mean()
averages = averages.reindex(days)
print(averages.round(2).to_string())

# plotting the average traffic for each bridge
averages[bridges].plot(kind='bar', color=['#A78BFA', '#FFB580', '#72D6A0', '#F48FA7'])

plt.xlabel('Day')
plt.ylabel('Avg bicycle count')
plt.title('Avg bicycle traffic by bridge')
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig('weekly_traffic.png')

# plotting the average total traffic for each day
plt.figure()

plt.bar(days, averages['Total'], color='#72D6A0')

plt.xlabel('Day')
plt.ylabel('Avg total bicycle count')
plt.title('Avg total bicycle traffic by day')
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig('total_weekly_traffic.png')

# splitting the data to predict the day based on bicycle counts
x = dataset_2[bridges]
y = dataset_2['Day']

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)

s = StandardScaler()
xtrain = s.fit_transform(xtrain)
xtest = s.transform(xtest)

# predicting the day using gaussian naive bayes
model1 = GaussianNB()
model1.fit(xtrain, ytrain)
pred1 = model1.predict(xtest)
acc1 = accuracy_score(ytest, pred1)

print('\nGaussian Naive Bayes')
print('Accuracy:', acc1 * 100, '%')

print(pandas.crosstab(ytest, pred1, rownames=['Actual'], colnames=['Predicted']).reindex(index=days, columns=days, fill_value=0))

# predicting the day using knn
model2 = KNeighborsClassifier(n_neighbors=5)

model2.fit(xtrain, ytrain)

pred2 = model2.predict(xtest)

acc2 = accuracy_score(ytest, pred2)

print('\nK Nearest Neighbors')
print('Accuracy:', acc2 * 100, '%')

print(pandas.crosstab(ytest, pred2, rownames=['Actual'], colnames=['Predicted']).reindex(index=days, columns=days, fill_value=0))

# comparing the accuracy of both models
if acc1 > acc2:
    print('\nGaussian Naive Bayes did better.')

elif acc2 > acc1:
    print('\nK-Nearest Neighbors did better.')

else:
    print('\nBoth models did equally well.')

b_acc = (ytest == ytrain.mode()[0]).mean()
print('Base Accuracy:', b_acc * 100, '%')

plt.show()

clc, clearvars, close all

% Extract the info from input file (iris dataset)
file = fopen('iris.data');
raw_data = textscan(file, '%f %f %f %f %s', 150, 'Delimiter', ',');

% Data Proprocess Pt.1 ----------------------------------------------------
features = cell2mat(raw_data(:, 1:4)); % Read first 4 columns as features
label = raw_data{1,5}; % Last column is Class

% Checking the Unique values for classes
% disp(unique(label)) % Iris-setosa, Iris-versicolor, Iris-virginica


% One-Hot Encoding -----------

% Create an empty array with the length of rows
encoded_label = zeros(size(label, 1),3);
numeric_label = zeros(size(label, 1), 1);

% Fill it with new encoded labels
for i = 1:size(label)
    if strcmp(label(i), "Iris-setosa") == 1
        encoded_label(i, 1) = 1;
        encoded_label(i, 2) = 0;
        encoded_label(i, 3) = 0;
        numeric_label(i, 1) = 1;

    elseif strcmp(label(i), "Iris-versicolor") == 1
        encoded_label(i, 1) = 0;
        encoded_label(i, 2) = 1;
        encoded_label(i, 3) = 0;
        numeric_label(i, 1) = 2;
    else
        encoded_label(i, 1) = 0;
        encoded_label(i, 2) = 0;
        encoded_label(i, 3) = 1;
        numeric_label(i, 1) = 3; 
    end
end

%disp(label)


% EDA ---------------------------------
% Concatinate features to labels 
dataset = [features numeric_label encoded_label];

figure(1);
scatter(dataset(:,3), dataset(:,4), MarkerFaceColor="red")
title 'Iris Flower Dataset';
xlabel 'Petal Length (cm)';
ylabel 'Petal Width (cm)';

figure(2);
scatter(dataset(:,1), dataset(:,2), MarkerFaceColor="green")
title 'Iris Flower Dataset';
xlabel 'Sepal Length (cm)';
ylabel 'Sepal Width (cm)';

% Data Proprocess Pt.2 ---------------------------------------------------
% train test splitting (80-20)
cv = cvpartition(size(dataset, 1), "HoldOut", 0.2);
index = cv.test;
training_data = dataset(~index, :);
test_data = dataset(index, :);


% K-means Implementation -------------------------------------------------
k = 3;
[idx,C] = kmeans(training_data,k);

% Defining a grid 
% range = (min value, step = 0.01, max value)
x1 = min(training_data(:,3)):0.01:max(training_data(:,3)); % Petal Length
x2 = min(training_data(:,4)):0.01:max(training_data(:,4)); % Petal Width
[x1G,x2G] = meshgrid(x1,x2);
XGrid = [x1G(:),x2G(:)];

idx2Region = kmeans(XGrid,3,'MaxIter',100);

figure(3);
gscatter(XGrid(:,1),XGrid(:,2),idx2Region, [0, 0.5, 0.5; 1, 0.4, 0.4; 0.7, 0.5, 0.9]);
hold on;
plot(training_data(:,3),training_data(:,4),'o', ColorMode='manual', MarkerFaceColor='black');
title 'Iris Dataset';
xlabel 'Petal length in cm'; 
ylabel 'Petal width in cm'; 
legend('Cluster 1','Cluster 2','Cluster 3','Samples');
hold off;


% Calculate Variance to find data dispersion ------------------------------
max_distance = 0;
for i=1:k-1
    dist(i) = sum((C(i,:) - C(i+1, :)).^2); % Distance between centers
    if dist(i) > max_distance
        max_distance = dist(i);
    end
end

% This is the radial of each center
dispersion = (max_distance/sqrt(2*k))*ones(k,1);

% X_train, y_train, X_test, y_test assigining
X_train = training_data(:, 1:4);
y_train = training_data(:, 5);
y_train_encoded = training_data(:, 6:8);
X_test = test_data(:, 1:4);
y_test = test_data(:, 5);
y_test_encoded = test_data(:, 6:8);
C = C(:,1:4);


% Finding weights ---------------------------------------------------------
% Applying RBF to training set
goal = zeros(k,length(y_train));

for i=1:length(X_train)
    sample = X_train(i,:);
    for j = 1:k
        goal(j,i) = exp(-(sample-C(j,:))*(sample-C(j,:))'/(2*dispersion(j)^2));
    end
end

params = pinv(goal)'* y_train_encoded;


% Applying RBF to training set
goal_test = zeros(k,length(y_test));

for i = 1:length(X_test)
    sample = X_test(i,:);
    for j = 1:k
        goal_test(j,i) = exp(-(sample-C(j,:))*(sample-C(j,:))'/(2*dispersion(j)^2));
    end
end

% Evaluation --------------------------------------------------------------

encoded_prediction = (goal_test'* params);
prediction = zeros(size(label, 1),1);

for i = 1:length(X_test)
    encoded_prediction(i) = softmax(encoded_prediction(i));
    [val, col] = max(encoded_prediction(i,:));
    predict(i) = col;
end

% accuracy metric
acc = (sum(predict==y_test')/length(y_test))*100;

fprintf("ACC = %.3f\n", acc)
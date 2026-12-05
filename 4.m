clc, clearvars, close all

% Initialization
x = -6:0.1:6;
y = sin(x) + x.*cos(3.*x); 

% Training function: Resilient Backpropagation
tf = "trainrp"; 

% Number of neurons in the hidden layer
hidden_neurons = 15; 
net = fitnet(hidden_neurons);

% Data Splitting and Training Customization
net.trainParam.epochs=1000;
net.trainParam.max_fail=10;
net.Divideparam.trainRatio=0.8;
net.Divideparam.valRatio=0.10;
net.Divideparam.testRatio=0.10;

% ----------------------------------------------------
%% Second method of splitting (Optional)

%% 1. Get the total number of samples
%n_samples = numel(x); 

%% 2. Select a random permutation of indices
%idx = randperm(n_samples); 

%% Specify an spliting ratio
%train_ratio = 0.8; 
%n_train = round(train_ratio * n_samples);

%% Pick 0.8 percent of your data as train and rest as test
%train_idx = idx(1:n_train); 
%test_idx = idx(n_train+1:end); 

%x_train = x(train_idx); 
%y_train = y(train_idx); 
%x_test = x(test_idx);
%y_test = y(test_idx); 
% ----------------------------------------------------

% Training ...
net = train(net,x,y);
net_out = net(x);

% Testing ...
perf = perform(net,net_out,y);
range=-6:0.05:6;
y2=net(range);

% Visualize
figure(1)
scatter(x,y,'red',Marker='x');hold on
plot(range,y2,'b',LineWidth=1);hold off


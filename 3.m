clc, clearvars, close all

% Initialization
lr = 0.15;                     % Learning Rate
error = 0;                     % Init error value
threshold = 10e-4;             % Acceptable error 
epochs = 100000;               % Number of Epochs
error_list = zeros(1, epochs); % For future Visualization 
stopped_at = 0;                % The epoch that model stopped the training

% XOR LOGIC 
points = [0 0 1 1; 0 1 0 1];
labels = [0 1 1 0];

% Preprocessing (Get the Min Max values first)
max_x = max(points(1,:));
min_x = min(points(1,:));
max_y = max(points(2,:));
min_y = min(points(2,:));

% Now scale them using MinMax Scaling (first X then y)
for i = 1:numel(points(1,:))
    points(1,i) = (points(1,i) - min_x)/(max_x - min_x);
    points(2,i) = (points(2,i) - min_y)/(max_y - min_y);
end

% Sigmoid Activation function definition
function out = sigmoid_func(wx)
    out = tansig(wx);
end

%function out = sigmoid_func(wx)
%    out = 1 / (1 + exp(-wx)); 
%end


% Weight Initialization
w_1_0 = [rand(), rand(), rand()];
w_1_1 = [rand(), rand(), rand()];
w_2 = [rand(), rand(), rand()];


for epoch = 1:epochs
    % for each epoch do as follows:
    fprintf("=====================================\n")
    fprintf("Epoch: %d \n", epoch)
    error = 0;
    for i = 1:length(points)
        % Forward Pass: 
        % pass in the inputs and calculate the outputs of
        % each hidden layer
        out_1_0 = sigmoid_func(points(1, i) * w_1_0(1) + points(2, i) * w_1_0(2) + w_1_0(3));
        out_1_1 = sigmoid_func(points(1, i) * w_1_1(1) + points(2, i) * w_1_1(2) + w_1_1(3));
        out_2 = sigmoid_func(out_1_0 * w_2(1) + out_1_1 * w_2(2) + w_2(3));

        % Calculate error
        target = labels(i);
        error = error + 1/2*((target - out_2)^2);

        % Logging the results 
        fprintf("x1 = %d  output = %d \n", points(1, i), out_2)
        fprintf("x2 = %d  target = %d \n\n", points(2, i), target)

        % Back propagation
        delta_2 = (target - out_2) * (out_2) * (1 - out_2);

        % Update output weights
        w_2(1) = w_2(1) + lr * delta_2 * out_1_0;
        w_2(2) = w_2(2) + lr * delta_2 * out_1_1;
        w_2(3) = w_2(3) + lr * delta_2;

        % Calculate delta for each layer
        delta_1_0 = delta_2 * w_2(1) * out_1_0 * (1 - out_1_0);
        delta_1_1 = delta_2 * w_2(2) * out_1_1 * (1 - out_1_1);
        
        % Update Hidden Layer Weights
        w_1_0(1) = w_1_0(1) +  lr * delta_1_0 * points(1, i);
        w_1_0(2) = w_1_0(2) +  lr * delta_1_0 * points(2, i);
        w_1_0(3) = w_1_0(3) +  lr * delta_1_0;

        w_1_1(1) = w_1_1(1) +  lr * delta_1_1 * points(1, i);
        w_1_1(2) = w_1_1(2) +  lr * delta_1_1 * points(2, i);
        w_1_1(3) = w_1_1(3) +  lr * delta_1_1;

    end

    % Logging error values per epoch
    fprintf("Error = %f \n", error);
    error_list(epoch) = error;
    
    % If the error value reached a desired value (< set threshold)
    if error < threshold
        % Stop the loop and print a success msg
        stopped_at = epoch;
        fprintf("Gotcha! Coverged to a soloution\n")
        break
    end
end     

% If the epochs finished and the model didnt find a soloution
if stopped_at == 0
    stopped_at = epochs;
    fprintf("Didnt converge to a soloution\n")
end



% Visualization pt 1 : Create a figure a plot the XOR logic in/out
figure(1)
plotpv(points, labels)
hold on
grid on 

% Create an X-axis with 50 fairly separated points from -4 to 5 
x = linspace(-4,5, 50);
% Correspounding y values for each layer
y1 = -(w_1_0(1)/w_1_0(2))*x + w_1_0(3)/w_1_0(2) + 1.5;
y2 = -(w_1_1(1)/w_1_1(2))*x + w_1_1(3)/w_1_1(2) + 1.5;
% Plot the lines in "Red" color with adjusted line width
plot(x, y1, 'r-', LineWidth=1.5);
plot(x, y2, 'r-', LineWidth=1.5);
hold on

% Visualization pt 2: Plot the error per epoch values 
figure(2)
% The X-axis should be values of 1 to last successful epoch
x = 1:1:stopped_at;
% From the list of error values pick all the indices untill the last epoch
error_list = error_list(1:stopped_at);
plot(x, error_list)
grid on


% Visualization pt 3: 3D plot of the results
outputs = zeros(1, 4);
% Feed in all the input poinits to  the model
for i = 1:length(points)
    % Calculate outputs of each layer
    out_1_0 = sigmoid_func(points(1, i) * w_1_0(1) + points(2,i) * w_1_0(2) + w_1_0(3));
    out_1_1 = sigmoid_func(points(1, i) * w_1_1(1) + points(2,i) * w_1_1(2) + w_1_1(3));
    out_2 = sigmoid_func(out_1_0 * w_2(1) + out_1_1 * w_2(2) + w_2(3));
    % Return the final output 
    outputs(i) = out_2;
end 

% Create a new figure 
figure(3)
% Use plot3 to visualize points and outputs on a 3D plane
plot3(points(1,:), points(2, :), outputs, "x", 'Color', 'g', 'MarkerSize', 12)
grid on






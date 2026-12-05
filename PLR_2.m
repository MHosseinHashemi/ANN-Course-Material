% What is NOR
model_input = [0 0; 0 1; 1 0; 1 1];
expected_output = [1; 0; 0; 0];

% -----------------------------------------------------
% Initialization
w = rand(2, 1);
lr = 0.1; % Learning rate
epochs = 15;
bias = 0; % Just to make the plot look better

% -----------------------------------------------------
% Define the Activation Function
function output = Activation_Function(x)
    % Set all values to 1 unless the input is negative
    output = ones(size(x));
    output(x < 0) = 0; % Set to 0 for negative inputs
end

% Prepare the figure for plotting
figure;
hold on;
colors = ['r', 'b']; % Red for output 0, Blue for output 1
xlabel('Input 1');
ylabel('Input 2');
axis([-2.0 2.0 -2.0 2.0]); % Set axis limits

% Plot the points initially
for i = 1:size(model_input, 1)
    plot(model_input(i, 1), model_input(i, 2), 'o', 'MarkerFaceColor', colors(expected_output(i) + 1), 'MarkerEdgeColor', 'k');
end

% -----------------------------------------------------
first_boundary_plotted = false;  % Flag to track when the first epoch boundary is plotted

for epoch = 1:epochs
    u = model_input * w + bias; 
    
    % Now pass it through the Activation_Function
    out = Activation_Function(u);
    
    % Check if the prediction is accurate
    stop_flag = sum(out ~= expected_output);
    
    % Display current inputs and outputs
    disp(['Epoch: ', num2str(epoch)]);
    disp(['Predicted Output: ', num2str(out')]);
    disp(['Expected Output: ', num2str(expected_output')]);
    disp("------------------------------------------")

    if stop_flag == 0
        disp('Training completed successfully.');
        % Plot the final decision boundary
        x_vals = -2.0:0.1:2.0; 
        % Calculate corresponding y values
        y_vals = -(w(1) * x_vals + bias) / w(2); 
        plot(x_vals, y_vals, 'b-', 'LineWidth', 2, 'DisplayName', 'Final Decision Boundary');
        break; 
        
    else 
        % Iterate over each sample and calculate the Error
        for i = 1:size(expected_output, 1)
            error = expected_output(i) - out(i);
            
            % Update weights
            w = w + (lr * error) * (model_input(i, :)');
            
            % Update the bias
            bias = bias + lr * error;
        end 
        
        % Plot the decision boundary for the first epoch
        if epoch == 1 && ~first_boundary_plotted
            x_vals = -2.0:0.1:2.0; % x values for decision boundary
            y_vals = -(w(1) * x_vals + bias) / w(2); % Calculate corresponding y values
            plot(x_vals, y_vals, 'g--', 'LineWidth', 2, 'DisplayName', 'Initial Decision Boundary');
            first_boundary_plotted = true;  
        end
        
        % Plot the decision boundary after each epoch
        x_vals = -2.0:0.1:2.0; % x values for decision boundary
        y_vals = -(w(1) * x_vals + bias) / w(2); % Calculate corresponding y values
        plot(x_vals, y_vals, 'r--', 'LineWidth', 0.5, 'DisplayName', ['Epoch ' num2str(epoch)]);
    end
end

% legend show;
title('Perceptron Training (NOR Gate): Decision Boundary');
hold off;

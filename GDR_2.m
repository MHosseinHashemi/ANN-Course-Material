% What is GDR(Generalized Delta Rule)
% Delta_W = lr * (target - output) * output * (1-output) * model_input

% -----------------------------------------------------
% Initialization

% model_input = rand(10, 2);  % This is also correct but it may produce non-linearly solvable problems 
model_input = rand(10, 2); 
expected_output = [1,1,1,1,1,0,0,0,0,0];
w = rand(2, 1);
lr = 0.5; 
epochs = 100;
bias = 0;
first_boundary_plotted = false;


% -----------------------------------------------------
% Define the Activation Function

function output = Activation_Function(x)
    output = 1 ./ (1 + exp(-x));  % Sigmoid function 
end


% -----------------------------------------------------
% Visualization Prepration

figure;  
hold on;  
colors = ['r', 'b']; % Red for output 0, Blue for output 1
xlabel('Input 1');
ylabel('Input 2');
% axis([0.0 1.0 0.0 1.0]); % Set axis limits
axis([0.0 1.0 0.0 1.0]);

% Plot the points 
for i = 1:size(model_input, 1)
    plot(model_input(i, 1), model_input(i, 2), 'o', 'MarkerFaceColor', colors(expected_output(i) + 1), 'MarkerEdgeColor', 'k');
end


% -----------------------------------------------------
% Training

for epoch = 1:epochs
    u = model_input * w + bias; 
    
    % Now pass it through the Activation_Function
    out = Activation_Function(u);
    
    % Initially check if the predictions are 100% accurate
    stop_flag = isequal(round(out), expected_output);
    
    % Display current inputs and outputs
    disp(['Epoch: ', num2str(epoch)]);
    disp(['Predicted Output: ', num2str(round(out'))]);
    disp(['Expected Output: ', num2str(expected_output)]);

    if stop_flag == 1
        disp('Training completed successfully.');
        break; 
        
    else 
        % Iterate over each sample and calculate the Error
        for i = 1:size(expected_output, 2)
            error = expected_output(i) - out(i);
            
            % Update weights (Delta-Rule)
            delta_w = lr * (error) * out(i) * (1 - out(i)) * (model_input(i, :)');
            w = w + delta_w;
            
            % Update the bias
            bias = bias + (lr * error) * out(i) * (1 - out(i));
        end 


        % Same Visualization as Question 1
        if epoch == 1 && ~first_boundary_plotted
            x_vals = 0.0:0.1:1.0; 
            y_vals = -(w(1) * x_vals + bias) / w(2); 
            plot(x_vals, y_vals, 'g--', 'LineWidth', 2, 'DisplayName', 'Initial Decision Boundary');
            first_boundary_plotted = true;  
        end
        
        % Same Visualization as Question 1
        x_vals = 0.0:0.1:1.0; 
        y_vals = -(w(1) * x_vals + bias) / w(2); 
        plot(x_vals, y_vals, 'r--', 'LineWidth', 0.5, 'DisplayName', ['Epoch ' num2str(epoch)]);
    end
end

hold off;  
xlabel('Input Feature 1');
ylabel('Input Feature 2');
title('Decision Boundary Over Epochs');

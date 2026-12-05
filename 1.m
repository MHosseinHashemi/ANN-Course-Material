x = -5:0.1:5;

% Define the Sigmoid Function = 1/(1+e^-x)
sig = 1./(1+exp(-x))

% Define the Gaussian Function = a*e^(-((x-b)^2)/(2*c^2)
% where 
% a : height of the curve's peak = Default (1)
% b	: the position of the center of the peak = Default (0)
% c	: the standard deviation = Default (1)

% Instantiation
a = 1;  
b = 0; % Mean  
c = 1; % Sigma

gauss = a*exp(-((x-b).^2)/(2*c^2))

% Visualize the functions 
figure;

% Plot sigmoid 
subplot(2,1,1); 
plot(x, sig, 'r');
title("Sigmoid");
xlabel("x");
ylabel("f(x)");
grid on;

% Plot Gaussian 
subplot(2,1,2); 
plot(x, gauss, 'g');
title("Gaussian (a=1, b=0, c=1)");
xlabel("x");
ylabel("f(x)");
grid on;

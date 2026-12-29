function x = tanhMap(w,b,x0,N)
%TANHMAP  Iterate the scalar recurrence x_{t+1} = tanh(w x_t + b).
%   X = TANHMAP(W,B,X0,N) starts from X0 and returns the row vector
%   [x_0, x_1, ..., x_N], so X(t+1) is the state after t steps.  That is
%   N+1 values: MATLAB indexes from 1, so x_0 is stored in X(1).
%   W is the feedback strength and B the constant input (B = 0 in the core
%   experiment).

x    = zeros(1,N+1);
x(1) = x0;
for t = 1:N
    x(t+1) = tanh(w*x(t) + b);
end
end

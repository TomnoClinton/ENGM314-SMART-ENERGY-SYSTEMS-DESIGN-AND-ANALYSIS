%% =========================================================
%  ENGM314 – Project 4: Task 4 – MATLAB Verification
%  Using the 6 manually selected points
%% =========================================================

%% --- Define the 6 points ---
X_manual = [0.70, 1.20;   % A - Tech 2
            0.80, 1.30;   % B - Tech 2
            0.90, 1.10;   % C - Tech 2
            1.10, 0.90;   % D - Tech 1
            1.20, 0.80;   % E - Tech 1
            1.30, 0.90];  % F - Tech 1

Y_manual = categorical([1; 1; 1; 0; 0; 0]);

%% --- Train SVM ---
SVMModel_manual = fitcsvm(X_manual, Y_manual, ...
    'KernelFunction', 'linear', ...
    'BoxConstraint',  1e6, ...
    'Standardize',    false, ...
    'ClassNames',     categorical([0, 1]));

%% --- Extract results ---
w_matlab = SVMModel_manual.Beta;
b_matlab  = SVMModel_manual.Bias;
SV_manual = SVMModel_manual.SupportVectors;

%% --- Print everything ---
fprintf('==============================================\n');
fprintf('  Task 4: MATLAB vs Manual Verification\n');
fprintf('==============================================\n');
fprintf('MATLAB weight vector:\n');
fprintf('  w1 = %.6f\n', w_matlab(1));
fprintf('  w2 = %.6f\n', w_matlab(2));
fprintf('  b  = %.6f\n', b_matlab);
fprintf('\nw2/w1 ratio = %.6f\n', w_matlab(2)/w_matlab(1));
fprintf('Margin width = %.6f\n', 2/norm(w_matlab));
fprintf('\nSupport Vectors:\n');
disp(SV_manual);
fprintf('==============================================\n');
fprintf('Manual result:  w = [-1, +1],  b = 0\n');
fprintf('w2/w1 ratio (manual) = %.6f\n', 1/-1);
fprintf('Margin width (manual) = %.6f\n', 2/norm([-1,1]));
fprintf('==============================================\n');
%% =========================================================
%  ENGM314 – Project 4: Linear SVM for Technology Selection
%  Task 2: Linear SVM Model Development
%  Dataset: svm_dataset_large_B.csv
%% =========================================================

%% --- Step 1: Load the dataset (same as Task 1) ---
data = readtable('svm_dataset_large_B.xlsx');

X = [data.supply_demand_ratio, data.logistics_cost_index]; % Feature matrix (500x2)
Y = data.label_choose_tech2;                                % Labels (500x1)

% Convert labels to categorical (required by fitcsvm)
Y = categorical(Y);

%% --- Step 2: Train the Linear Hard-Margin SVM ---
% BoxConstraint set to a very large value to approximate hard-margin SVM
SVMModel = fitcsvm(X, Y, ...
    'KernelFunction', 'linear', ...   % Linear kernel
    'BoxConstraint',  1e6, ...        % Very large = hard margin approximation
    'Standardize',    false, ...      % Do NOT standardise (keep original units)
    'ClassNames',     categorical([0, 1]));

%% --- Step 3: Extract and display model parameters ---

% Weight vector w
w = SVMModel.Beta;

% Bias term b
b = SVMModel.Bias;

% Support vector coordinates
SV = SVMModel.SupportVectors;

% Number of support vectors
numSV = size(SV, 1);

%% --- Step 4: Print results to Command Window ---
fprintf('==============================================\n');
fprintf('  Task 2: Linear SVM Model Parameters\n');
fprintf('==============================================\n');
fprintf('Weight vector:\n');
fprintf('  w1 (supply_demand_ratio)  = %.6f\n', w(1));
fprintf('  w2 (logistics_cost_index) = %.6f\n', w(2));
fprintf('\nBias term:\n');
fprintf('  b = %.6f\n', b);
fprintf('\nNumber of support vectors: %d\n', numSV);
fprintf('\nDecision boundary equation:\n');
fprintf('  %.4f * x1 + %.4f * x2 + %.4f = 0\n', w(1), w(2), b);
fprintf('==============================================\n');
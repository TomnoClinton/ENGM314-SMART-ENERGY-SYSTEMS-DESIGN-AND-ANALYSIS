%% =========================================================
%  ENGM314 – Project 4: Task 5 – Classify New Scenarios
%% =========================================================

%% --- Step 1: Load full dataset and retrain SVM ---
data = readtable('svm_dataset_large_B.xlsx');

X = [data.supply_demand_ratio, data.logistics_cost_index];
Y = categorical(data.label_choose_tech2);

SVMModel = fitcsvm(X, Y, ...
    'KernelFunction', 'linear', ...
    'BoxConstraint',  1e6, ...
    'Standardize',    false, ...
    'ClassNames',     categorical([0, 1]));

%% --- Step 2: Define the 4 new scenarios ---
X_new = [0.80, 1.30;   % Scenario 1
         1.20, 0.85;   % Scenario 2
         0.90, 1.10;   % Scenario 3
         1.30, 0.75];  % Scenario 4

%% --- Step 3: Classify using the trained model ---
[labels, scores] = predict(SVMModel, X_new);

%% --- Step 4: Also compute f(x) manually using w and b ---
w = SVMModel.Beta;
b = SVMModel.Bias;

fprintf('==============================================\n');
fprintf('  Task 5: Classification of New Scenarios\n');
fprintf('==============================================\n');
fprintf('%-12s %-10s %-10s %-10s %-15s\n', ...
    'Scenario', 'x1', 'x2', 'f(x)', 'Predicted Class');
fprintf('--------------------------------------------------------------\n');

scenario_names = {'S1','S2','S3','S4'};
for i = 1:4
    fx = w(1)*X_new(i,1) + w(2)*X_new(i,2) + b;
    fprintf('%-12s %-10.2f %-10.2f %-10.4f %-15s\n', ...
        scenario_names{i}, X_new(i,1), X_new(i,2), fx, char(labels(i)));
end
fprintf('==============================================\n');